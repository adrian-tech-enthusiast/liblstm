/*
  +----------------------------------------------------------------------+
  | Copyright 2024-2026 Adrián Morelos                                   |
  +----------------------------------------------------------------------+
  | This source file is subject to the Apache License 2.0 that is        |
  | bundled with this package in the file LICENSE, and is available      |
  | through the World Wide Web at                                        |
  | <https://www.apache.org/licenses/LICENSE-2.0>.                       |
  |                                                                      |
  | SPDX-License-Identifier: Apache-2.0                                  |
  +----------------------------------------------------------------------+
  | Author: Adrián Morelos <https://github.com/adrian-tech-enthusiast>   |
  +----------------------------------------------------------------------+
*/

/**
 * @file add_text.c
 * @brief Learns to add two numbers that are written as text: it reads `12+30` and writes ` 42`.
 *
 * The question has from three to five characters, and the answer always three. So the program needs
 * a pair: the encoder reads the whole question, and then the decoder writes the answer. A tenth of
 * the 10,000 questions is kept out of the training, and at the end the pair answers them.
 *
 * Compile it with:
 *   gcc -O2 -o add_text add_text.c -llstm -lprng -lmatrixmath_serializer -ljson -lfile -lstr \
 *     -lmatrixmath -llogger -lallocator -lm
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <lstm.h>
#include <prng.h>

/**
 * The characters of the questions and the answers. Each one is a class.
 */
#define ALPHABET "0123456789+ "

/**
 * How many characters there are.
 */
#define CLASS_COUNT 12

/**
 * The length of every answer, such as " 42".
 */
#define ANSWER_LENGTH 3

/**
 * The two numbers go from 0 to 99, so there are 100 times 100 questions.
 */
#define NUMBER_COUNT 100
#define PAIR_COUNT 10000

/**
 * How many updates the training has, and how many questions each of them.
 */
#define UPDATE_COUNT 10000
#define BATCH_SIZE 32

/**
 * How many questions are kept out of the training, and how many of them must be right at the end.
 */
#define KEPT_OUT_COUNT 1000
#define LEAST_RIGHT 950

/**
 * Two numbers to add.
 */
struct question {

  /**
   * The first number.
   *
   * @var int first.
   */
  int first;

  /**
   * The second number.
   *
   * @var int second.
   */
  int second;
};

/**
 * Give libprng's next number to the library, for the first weights.
 *
 * @param void *state
 *   The generator.
 *
 * @return double
 *   A number in [0, 1).
 */
static double draw_number(void *state) {
  return prng_next_double(state);
}

/**
 * Make a matrix of a text: a row for each character, with a 1 in the column of its class.
 *
 * @param const char *text
 *   The text.
 *
 * @return struct matrix*
 *   The matrix, which matrix_destroy() frees. NULL when a character isn't in the alphabet, or
 *   the memory is missing.
 */
static struct matrix* encode_text(const char *text) {
  int length = (int)strlen(text);
  struct matrix *matrix = matrix_create(length, CLASS_COUNT);
  for (int step = 0; matrix != NULL && step < length; step++) {
    // The class is the number of characters before it in the alphabet.
    const char character[] = {text[step], '\0'};
    size_t place = strcspn(ALPHABET, character);

    // Any other character has no column. Its row would stay all zeros, and the pair would learn it.
    if (matrix_set(matrix, step, (int)place, 1.0) == NULL) {
      matrix_destroy(matrix);
      return NULL;
    }
  }
  return matrix;
}

/**
 * Make the matrices of a question and of its answer.
 *
 * @param struct question question
 *   The question.
 * @param struct matrix **input
 *   Where the question's matrix goes.
 * @param struct matrix **expected
 *   Where the answer's matrix goes.
 *
 * @return int
 *   0 on success; otherwise 1. Both are freed by the caller.
 */
static int encode_question(struct question question, struct matrix **input, struct matrix **expected) {
  char text[32];
  (void)snprintf(text, sizeof(text), "%d+%d", question.first, question.second);
  *input = encode_text(text);
  (void)snprintf(text, sizeof(text), "%*d", ANSWER_LENGTH, question.first + question.second);
  *expected = encode_text(text);
  return (*input == NULL || *expected == NULL) ? 1 : 0;
}

/**
 * Do one update with random questions.
 *
 * @param struct lstm_pair *pair
 *   The pair.
 * @param const struct question *questions
 *   The questions of the training.
 * @param struct prng *prng
 *   The generator.
 * @param double *loss
 *   Where the loss is written.
 *
 * @return int
 *   0 on success; otherwise 1.
 */
static int train_once(struct lstm_pair *pair, const struct question *questions, struct prng *prng, double *loss) {
  struct matrix *inputs[BATCH_SIZE];
  struct matrix *expected[BATCH_SIZE];
  int status = 0;
  for (int i = 0; i < BATCH_SIZE; i++) {
    uint64_t place = prng_next_below(prng, PAIR_COUNT - KEPT_OUT_COUNT);
    status += encode_question(questions[place], &inputs[i], &expected[i]);
  }
  if (status == 0) {
    status = lstm_pair_train(pair, inputs, expected, BATCH_SIZE, loss);
  }
  for (int i = 0; i < BATCH_SIZE; i++) {
    matrix_destroy(inputs[i]);
    matrix_destroy(expected[i]);
  }
  return status;
}

/**
 * Ask the pair for a sum.
 *
 * @param struct lstm_pair *pair
 *   The pair.
 * @param struct question question
 *   The question.
 * @param char *answer
 *   Where the answer is written: ANSWER_LENGTH characters, and the zero byte behind them. It is
 *   empty when the pair can't answer.
 */
static void ask(struct lstm_pair *pair, struct question question, char *answer) {
  char text[32];
  (void)snprintf(text, sizeof(text), "%d+%d", question.first, question.second);
  struct matrix *input = encode_text(text);
  struct matrix *output = lstm_pair_predict(pair, input, ANSWER_LENGTH);
  int length = (output == NULL) ? 0 : ANSWER_LENGTH;
  for (int step = 0; step < length; step++) {
    // The likeliest character.
    int likeliest = 0;
    for (int i = 1; i < CLASS_COUNT; i++) {
      likeliest = (*matrix_get(output, step, i) > *matrix_get(output, step, likeliest)) ? i : likeliest;
    }
    answer[step] = ALPHABET[likeliest];
  }
  answer[length] = '\0';
  matrix_destroy(input);
  matrix_destroy(output);
}

/**
 * Train a pair, and count the sums it gets right among those that it has never seen.
 *
 * @param uint64_t seed
 *   The seed of all random numbers.
 *
 * @return int
 *   How many of the KEPT_OUT_COUNT sums are right, or -1 when something failed.
 */
static int learn_to_add(uint64_t seed) {
  // The two models. Only the states go from one to the other.
  const struct lstm_model_options encoder = {.input_size = CLASS_COUNT, .states_size = 32, .output_size = 1, .output = LSTM_OUTPUT_NUMBER, .learning_rate = 2.0, .gradient_limit = 1.0};
  const struct lstm_model_options decoder = {.input_size = CLASS_COUNT, .states_size = 32, .output_size = CLASS_COUNT, .output = LSTM_OUTPUT_CLASS, .learning_rate = 2.0, .gradient_limit = 1.0};
  struct prng *prng = prng_create(seed);
  struct lstm_pair *pair = (prng == NULL) ? NULL : lstm_pair_create(&encoder, &decoder, draw_number, prng);

  // All questions in a random order. The last thousand is kept out of the training.
  static struct question questions[PAIR_COUNT];
  for (int i = 0; i < PAIR_COUNT; i++) {
    questions[i].first = i / NUMBER_COUNT;
    questions[i].second = i % NUMBER_COUNT;
  }
  int status = (pair == NULL) ? 1 : prng_shuffle(prng, questions, PAIR_COUNT, sizeof(questions[0]));
  for (int update = 1; update <= UPDATE_COUNT && status == 0; update++) {
    double loss = 0.0;
    status = train_once(pair, questions, prng, &loss);
    if (status == 0 && update % 1000 == 0) {
      printf("update %5d: loss %.3f\n", update, loss);
    }
  }

  // The first few answers are printed, and all of them are counted.
  int right_count = (status == 0) ? 0 : -1;
  for (int i = 0; i < KEPT_OUT_COUNT && status == 0; i++) {
    struct question question = questions[PAIR_COUNT - KEPT_OUT_COUNT + i];
    char answer[ANSWER_LENGTH + 1];
    ask(pair, question, answer);
    right_count += (atoi(answer) == question.first + question.second) ? 1 : 0;
    if (i < 5) {
      printf("%d+%d = %s\n", question.first, question.second, answer);
    }
  }
  lstm_pair_destroy(pair);
  prng_destroy(prng);
  return right_count;
}

/**
 * Learn to add, and say how well it went.
 *
 * @param int argc
 *   How many arguments there are, with the program's name.
 * @param char **argv
 *   The arguments. The first one after the name is the seed; without it, the seed is 1.
 *
 * @return int
 *   EXIT_SUCCESS when at least LEAST_RIGHT sums are right; otherwise EXIT_FAILURE.
 */
int main(int argc, char **argv) {
  uint64_t seed = (argc > 1) ? strtoull(argv[1], NULL, 10) : 1;
  int right_count = learn_to_add(seed);
  if (right_count < 0) {
    printf("The training failed.\n");
    return EXIT_FAILURE;
  }
  printf("%d of %d sums that it has never seen are right.\n", right_count, KEPT_OUT_COUNT);
  return (right_count >= LEAST_RIGHT) ? EXIT_SUCCESS : EXIT_FAILURE;
}
