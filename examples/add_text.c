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
 * @brief Learns to add two numbers that are written as text: it reads "12+30" and writes " 42".
 *
 * The question has from three to five characters, and the answer always three. So the program needs
 * a pair: the encoder reads the whole question, and then the decoder writes the answer. A tenth of
 * the 10,000 questions is kept out of the training, and at the end the pair answers them.
 *
 * Compile it with:
 *   gcc -O2 -o add_text add_text.c -llstm -ldense -lparameter -lmatrixmath_serializer -ljson \
 *     -lfile -lstr -lmatrixmath -lprng -lallocator -lm
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <lstm_classes.h>
#include <lstm_pair.h>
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
 * The length of the longest question, such as "12+30", and of every answer, such as " 42".
 */
#define QUESTION_LENGTH 5
#define ANSWER_LENGTH 3

/**
 * The room for a question or an answer as text.
 */
#define TEXT_SIZE 32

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
#define TRAINING_COUNT (PAIR_COUNT - KEPT_OUT_COUNT)
#define LEAST_RIGHT 950

/**
 * A question with its right answer, as text and as the pair reads them.
 */
struct sum {

  /**
   * The question, such as "12+30".
   *
   * @var char question[TEXT_SIZE].
   */
  char question[TEXT_SIZE];

  /**
   * The right answer, such as " 42".
   *
   * @var char answer[TEXT_SIZE].
   */
  char answer[TEXT_SIZE];

  /**
   * The question as a matrix, with a row for each character.
   *
   * @var struct matrix *input.
   */
  struct matrix *input;

  /**
   * The right answer as a matrix.
   *
   * @var struct matrix *expected.
   */
  struct matrix *expected;
};

/**
 * Make a matrix of a text: a row for each character, with a 1 in the column of its class.
 *
 * @param const char *text
 *   The text, with at most QUESTION_LENGTH characters.
 * @param struct matrix **matrix_out
 *   Receives the matrix, which matrix_destroy() frees, or NULL after a refusal.
 *
 * @return enum lstm_status
 *   LSTM_OK, LSTM_BAD_ARGUMENT for a character that isn't in the alphabet, or LSTM_NO_MEMORY.
 */
static enum lstm_status encode_text(const char *text, struct matrix **matrix_out) {
  size_t classes[QUESTION_LENGTH] = {0};
  size_t length = 0;
  while (length < QUESTION_LENGTH && text[length] != '\0') {
    // The class is the number of characters before it in the alphabet. Any other character gets
    // CLASS_COUNT, which is no class.
    const char character[] = {text[length], '\0'};
    classes[length] = strcspn(ALPHABET, character);
    length++;
  }
  return lstm_classes_to_matrix(CLASS_COUNT, classes, length, matrix_out);
}

/**
 * Write a question and its answer, and make their matrices.
 *
 * @param size_t number
 *   Which question, below PAIR_COUNT.
 * @param struct sum *sum_out
 *   Receives all of it.
 *
 * @return enum lstm_status
 *   LSTM_OK, or LSTM_NO_MEMORY.
 */
static enum lstm_status create_sum(size_t number, struct sum *sum_out) {
  size_t first = number / NUMBER_COUNT;
  size_t second = number % NUMBER_COUNT;
  (void)snprintf(sum_out->question, TEXT_SIZE, "%zu+%zu", first, second); // Both texts are shorter.
  (void)snprintf(sum_out->answer, TEXT_SIZE, "%*zu", ANSWER_LENGTH, first + second); // The same.
  enum lstm_status status = encode_text(sum_out->question, &sum_out->input);
  return (status == LSTM_OK) ? encode_text(sum_out->answer, &sum_out->expected) : status;
}

/**
 * Create all sums in a random order.
 *
 * @param struct prng *prng
 *   The generator.
 * @param struct sum *sums_out
 *   Receives the PAIR_COUNT sums. The pointers of all of them are NULL before.
 *
 * @return enum lstm_status
 *   LSTM_OK, or the refusal.
 */
static enum lstm_status create_sums(struct prng *prng, struct sum *sums_out) {
  static size_t order[PAIR_COUNT];
  for (size_t i = 0; i < PAIR_COUNT; i++) {
    order[i] = i;
  }
  enum prng_status order_status = prng_shuffle_sizes(prng, order, PAIR_COUNT);
  enum lstm_status status = (order_status == PRNG_OK) ? LSTM_OK : LSTM_BAD_ARGUMENT;
  for (size_t i = 0; i < PAIR_COUNT && status == LSTM_OK; i++) {
    status = create_sum(order[i], &sums_out[i]);
  }
  return status;
}

/**
 * Train a pair with the first TRAINING_COUNT sums, and print how its loss falls.
 *
 * @param struct lstm_pair *pair
 *   The pair.
 * @param const struct sum *sums
 *   The sums.
 * @param struct prng *prng
 *   The generator, which draws the sums of each update.
 *
 * @return enum lstm_status
 *   LSTM_OK, or the refusal.
 */
static enum lstm_status train(struct lstm_pair *pair, const struct sum *sums, struct prng *prng) {
  enum lstm_status status = LSTM_OK;
  for (int update = 1; update <= UPDATE_COUNT && status == LSTM_OK; update++) {
    struct lstm_example examples[BATCH_SIZE];
    for (size_t i = 0; i < BATCH_SIZE; i++) {
      const struct sum *sum = &sums[prng_next_below(prng, TRAINING_COUNT)];
      examples[i] = (struct lstm_example){.input = sum->input, .expected = sum->expected};
    }
    double loss = 0.0;
    status = lstm_pair_train(pair, examples, BATCH_SIZE, &loss);
    if (status == LSTM_OK && update % 1000 == 0) {
      printf("update %5d: loss %.3f\n", update, loss);
    }
  }
  return status;
}

/**
 * Ask a pair for a sum.
 *
 * @param struct lstm_pair *pair
 *   The pair.
 * @param const struct matrix *question
 *   The question.
 * @param char *answer_out
 *   Receives the answer: ANSWER_LENGTH characters, and the zero byte behind them.
 *
 * @return enum lstm_status
 *   LSTM_OK, or the refusal.
 */
static enum lstm_status ask(struct lstm_pair *pair, const struct matrix *question, char *answer_out) {
  struct matrix *output = NULL;
  size_t classes[ANSWER_LENGTH] = {0};
  enum lstm_status status = lstm_pair_predict(pair, ANSWER_LENGTH, question, &output);
  if (status == LSTM_OK) {
    status = lstm_matrix_to_classes(output, classes, ANSWER_LENGTH);
  }
  matrix_destroy(&output);
  for (size_t step = 0; step < ANSWER_LENGTH; step++) {
    answer_out[step] = ALPHABET[classes[step]];
  }
  answer_out[ANSWER_LENGTH] = '\0';
  return status;
}

/**
 * Ask a pair for the sums that it has never seen, print the first five answers, and count the right
 * ones.
 *
 * @param struct lstm_pair *pair
 *   The pair.
 * @param const struct sum *sums
 *   The sums that were kept out: KEPT_OUT_COUNT of them.
 * @param size_t *right_count_out
 *   Receives how many answers are right.
 *
 * @return enum lstm_status
 *   LSTM_OK, or the refusal.
 */
static enum lstm_status count_right(struct lstm_pair *pair, const struct sum *sums, size_t *right_count_out) {
  enum lstm_status status = LSTM_OK;
  for (size_t i = 0; i < KEPT_OUT_COUNT && status == LSTM_OK; i++) {
    char answer[ANSWER_LENGTH + 1];
    status = ask(pair, sums[i].input, answer);
    *right_count_out += (status == LSTM_OK && strcmp(answer, sums[i].answer) == 0) ? 1 : 0;
    if (i < 5) {
      printf("%s = %s\n", sums[i].question, answer);
    }
  }
  return status;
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
  const struct lstm_pair_options options = {
    .input_size = CLASS_COUNT,
    .states_size = 32,
    .class_count = CLASS_COUNT,
    .learning_rates = {.encoder = 2.0, .decoder = 2.0},
    .gradient_limit = 1.0,
  };
  uint64_t seed = (argc > 1) ? strtoull(argv[1], NULL, 10) : 1;
  struct prng prng = prng_start(seed);
  static struct sum sums[PAIR_COUNT];
  struct lstm_pair *pair = NULL;
  size_t right_count = 0;
  enum lstm_status status = lstm_pair_create(&options, prng_uniform, &prng, &pair);
  if (status == LSTM_OK) {
    status = create_sums(&prng, sums);
  }
  if (status == LSTM_OK) {
    status = train(pair, sums, &prng);
  }
  if (status == LSTM_OK) {
    status = count_right(pair, &sums[TRAINING_COUNT], &right_count);
  }

  // What was created goes, also after a refusal. The pointers of the others are NULL.
  for (size_t i = 0; i < PAIR_COUNT; i++) {
    matrix_destroy(&sums[i].input);
    matrix_destroy(&sums[i].expected);
  }
  lstm_pair_destroy(&pair);
  if (status != LSTM_OK) {
    const char *reason = lstm_status_text(status);
    fprintf(stderr, "%s\n", reason);
    return EXIT_FAILURE;
  }
  printf("%zu of %d sums that it has never seen are right.\n", right_count, KEPT_OUT_COUNT);
  return (right_count >= LEAST_RIGHT) ? EXIT_SUCCESS : EXIT_FAILURE;
}
