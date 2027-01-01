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
 * @file read_numbers.c
 * @brief A model that reads a number in words, such as "two hundred forty-two...", and writes its
 * digits: "242".
 *
 * It goes the whole way, from texts to a prediction that is a text again:
 *
 *   1. libdataset keeps the texts: a row for each number from 0 to 999, with its words and digits.
 *   2. libdataset turns each text into a matrix, with a row for each character.
 *   3. libtraining trains the model with AdamW, and keeps the weights of the best epoch.
 *   4. The model reads the words of a number that it has never seen, and libdataset turns its
 *      output into a text.
 *
 * The model reads one character after the other, and writes a digit at each of the three dots. So
 * it has to remember the whole number until then.
 *
 * Compile it with:
 *   gcc -O2 -o read_numbers read_numbers.c -llstm -ltraining -ladamw -ldataset -lmatrixmath \
 *     -lprng -lallocator
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <allocator.h>
#include <dataset_encoders.h>
#include <lstm_model.h>
#include <prng.h>
#include <training.h>

/**
 * The characters of the words and of the digits. An answer has three of them: " 42" for 42.
 */
#define LETTERS "abcdefghijklmnopqrstuvwxyz- ."
#define DIGITS "0123456789 "

/**
 * The room for a text. The longest one is "three hundred seventy-three...", with 30 characters.
 */
#define TEXT_SIZE 64

/**
 * The numbers from 0 to 999: most of them are for the training, some choose its best epoch, and the
 * model never sees the others before the end.
 */
#define NUMBER_COUNT 1000
#define TRAINING_COUNT 600
#define CHOOSING_COUNT 200
#define TEST_COUNT (NUMBER_COUNT - TRAINING_COUNT - CHOOSING_COUNT)

/**
 * How many of the last ones must be right at the end, and how many are printed.
 */
#define LEAST_RIGHT 190
#define SHOWN_COUNT 5

/**
 * Everything that the program makes, for the functions that libtraining calls too.
 */
struct program {

  /**
   * The texts: a row for each number, such as 'forty-two...' and ' 42'.
   *
   * @var struct dataset *texts.
   */
  struct dataset *texts;

  /**
   * The rows of the texts in a random order.
   *
   * @var size_t rows[NUMBER_COUNT].
   */
  size_t rows[NUMBER_COUNT];

  /**
   * The words of each of these rows as a matrix: a row for each character.
   *
   * @var struct matrix *words[NUMBER_COUNT].
   */
  struct matrix *words[NUMBER_COUNT];

  /**
   * Its digits as a matrix: a row for each digit.
   *
   * @var struct matrix *digits[NUMBER_COUNT].
   */
  struct matrix *digits[NUMBER_COUNT];

  /**
   * Both as an example: first those for the training, then those that choose its best epoch, then
   * those for the end.
   *
   * @var struct lstm_example examples[NUMBER_COUNT].
   */
  struct lstm_example examples[NUMBER_COUNT];

  /**
   * The model.
   *
   * @var struct lstm_model *model.
   */
  struct lstm_model *model;

  /**
   * What the model said when libtraining last asked for an example or for the loss.
   *
   * @var enum lstm_status status.
   */
  enum lstm_status status;

  /**
   * How many epochs there were.
   *
   * @var size_t epoch_count.
   */
  size_t epoch_count;
};

/**
 * Write a number in words, with a dot for each digit of the answer.
 *
 * @param size_t number
 *   The number, below NUMBER_COUNT.
 * @param char *words_out
 *   Receives the words, such as "two hundred forty-two...". It has room for TEXT_SIZE characters.
 */
static void write_words(size_t number, char *words_out) {
  static const char *const names[] = {
    "", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
    "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
  };
  static const char *const tens[] = {"", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"};
  size_t rest = number % 100;
  size_t ones = (rest < 20) ? rest : rest % 10;
  const char *hundred = (number < 100) ? "" : " hundred";
  const char *space = (number < 100 || rest == 0) ? "" : " ";
  const char *hyphen = (rest < 20 || ones == 0) ? "" : "-";
  const char *last = (number == 0) ? "zero" : names[ones];
  (void)snprintf(words_out, TEXT_SIZE, "%s%s%s%s%s%s...", names[number / 100], hundred, space, tens[rest / 10], hyphen, last); // The longest text has 30 characters.
}

/**
 * Make the dataset: each number from 0 to 999 in words and in digits.
 *
 * @param struct program *program
 *   Receives the texts.
 *
 * @return const char*
 *   Why it didn't work, or NULL.
 */
static const char* create_texts(struct program *program) {
  enum dataset_status status = DATASET_OK;
  program->texts = dataset_create();
  for (size_t number = 0; number < NUMBER_COUNT && status == DATASET_OK; number++) {
    char words[TEXT_SIZE];
    char digits[TEXT_SIZE];
    write_words(number, words);
    (void)snprintf(digits, TEXT_SIZE, "%3zu", number); // It has three characters.
    status = dataset_add_texts(program->texts, (const char *[]) {words}, 1, (const char *[]) {digits}, 1);
  }
  return (status == DATASET_OK) ? NULL : dataset_status_text(status);
}

/**
 * Find both texts of an example.
 *
 * @param const struct program *program
 *   The program with its texts and their order.
 * @param size_t example
 *   Which example, below NUMBER_COUNT.
 * @param const char **words_out
 *   Receives its words, which belong to the dataset.
 * @param const char **digits_out
 *   Receives its digits, which belong to it too.
 */
static void find_texts(const struct program *program, size_t example, const char **words_out, const char **digits_out) {
  const struct data_row *row = dataset_row_at(program->texts, program->rows[example]);
  const struct data_entries *inputs = data_row_view_inputs(row);
  const struct data_entries *outputs = data_row_view_outputs(row);
  const struct data_entry *input = data_entries_at(inputs, 0);
  const struct data_entry *output = data_entries_at(outputs, 0);
  *words_out = data_entry_text(input);
  *digits_out = data_entry_text(output);
}

/**
 * Put the numbers in a random order, and turn the texts of each one into two matrices.
 *
 * @param struct program *program
 *   The program with its texts. It receives the examples.
 * @param struct prng *prng
 *   The generator.
 *
 * @return const char*
 *   Why it didn't work, or NULL.
 */
static const char* create_examples(struct program *program, struct prng *prng) {
  for (size_t i = 0; i < NUMBER_COUNT; i++) {
    program->rows[i] = i;
  }
  enum prng_status prng_status = prng_shuffle_sizes(prng, program->rows, NUMBER_COUNT);
  if (prng_status != PRNG_OK) {
    return prng_status_text(prng_status);
  }
  enum dataset_status status = DATASET_OK;
  for (size_t i = 0; i < NUMBER_COUNT && status == DATASET_OK; i++) {
    const char *words = NULL;
    const char *digits = NULL;
    find_texts(program, i, &words, &digits);
    status = dataset_encode_text(words, LETTERS, &program->words[i]);
    if (status == DATASET_OK) {
      status = dataset_encode_text(digits, DIGITS, &program->digits[i]);
    }
    program->examples[i] = (struct lstm_example){.input = program->words[i], .expected = program->digits[i]};
  }
  return (status == DATASET_OK) ? NULL : dataset_status_text(status);
}

/**
 * Calculate the gradient of one example, for libtraining.
 *
 * @param size_t example
 *   Which one.
 * @param size_t *loss_count_out
 *   Receives 1, because an example has one loss.
 * @param void *context
 *   The program.
 *
 * @return enum training_answer
 *   TRAINING_ANSWER_ADD, or TRAINING_ANSWER_STOP after a refusal.
 */
static enum training_answer run_example(size_t example, size_t *loss_count_out, void *context) {
  struct program *program = context;
  *loss_count_out = 1;
  program->status = lstm_model_compute_gradient(program->model, &program->examples[example], NULL);
  return (program->status == LSTM_OK) ? TRAINING_ANSWER_ADD : TRAINING_ANSWER_STOP;
}

/**
 * Calculate the loss after an epoch, on numbers that the training doesn't learn from, and print it
 * now and then.
 *
 * @param void *context
 *   The program.
 *
 * @return double
 *   The loss, or NaN after a refusal.
 */
static double compute_loss(void *context) {
  struct program *program = context;
  struct lstm_measure measure = {.loss = NAN, .right_share = NAN};
  program->status = lstm_model_measure(program->model, &program->examples[TRAINING_COUNT], CHOOSING_COUNT, &measure);
  program->epoch_count++;
  if (program->epoch_count == 1 || program->epoch_count % 10 == 0) {
    printf("epoch %2zu: loss %.4f, %5.1f %% of the digits are right\n", program->epoch_count, measure.loss, 100.0 * measure.right_share);
  }
  return measure.loss;
}

/**
 * Train the model, until the loss gets no better for some epochs. It ends with the weights of the
 * best one.
 *
 * @param struct program *program
 *   The program with its model and its examples.
 * @param struct prng *prng
 *   The generator, which puts the examples in a new order for each epoch.
 *
 * @return const char*
 *   Why it didn't work, or NULL.
 */
static const char* train(struct program *program, struct prng *prng) {
  struct training_settings settings = {
    .optimizer = adamw_default_settings(),
    .gradient_limit = 1.0,
    .batch_size = 8,
    .patience = 20,
    .max_epochs = 60,
  };
  settings.optimizer.learning_rate = 0.01;
  const struct training_examples examples = {
    .count = TRAINING_COUNT,
    .run_example = run_example,
    .compute_loss = compute_loss,
    .context = program,
    .prng = prng,
  };
  struct parameter_block blocks[10];
  size_t block_count = lstm_model_list_parameters(program->model, blocks, 10);
  struct training *training = NULL;
  enum training_status status = training_create(blocks, block_count, &settings, &examples, &training);
  if (status == TRAINING_OK) {
    status = training_run(training, NULL);
  }
  if (status == TRAINING_OK) {
    struct training_progress progress = training_measure_progress(training);
    printf("The model keeps the weights of epoch %zu, with the loss %.4f.\n", progress.best_epoch + 1, progress.best_loss);
  }
  training_destroy(&training);
  if (program->status != LSTM_OK) {
    return lstm_status_text(program->status);
  }
  return (status == TRAINING_OK) ? NULL : training_status_text(status);
}

/**
 * Let the model read the numbers that it has never seen. Print its first answers, and count the
 * right ones.
 *
 * @param struct program *program
 *   The program with its trained model.
 * @param size_t *right_count_out
 *   Receives how many of the TEST_COUNT answers are right.
 *
 * @return const char*
 *   Why it didn't work, or NULL.
 */
static const char* test(struct program *program, size_t *right_count_out) {
  for (size_t i = NUMBER_COUNT - TEST_COUNT; i < NUMBER_COUNT; i++) {
    struct matrix *output = NULL;
    char *answer = NULL;
    enum lstm_status status = lstm_model_predict(program->model, program->words[i], &output);
    if (status != LSTM_OK) {
      return lstm_status_text(status);
    }
    enum dataset_status decode_status = dataset_decode_text(output, DIGITS, &answer);
    matrix_destroy(&output);
    if (decode_status != DATASET_OK) {
      return dataset_status_text(decode_status);
    }
    const char *words = NULL;
    const char *digits = NULL;
    find_texts(program, i, &words, &digits);

    // The model gives a character at each step. Those at the three dots are its answer.
    const char *last_characters = &answer[strlen(answer) - strlen(digits)];
    *right_count_out += (strcmp(last_characters, digits) == 0) ? 1 : 0;
    if (i < NUMBER_COUNT - TEST_COUNT + SHOWN_COUNT) {
      printf("%30s %s\n", words, last_characters);
    }
    allocator_free(answer);
  }
  return NULL;
}

/**
 * Free everything that the program made, also after a refusal.
 *
 * @param struct program *program
 *   The program. What it never made is NULL.
 */
static void destroy_program(struct program *program) {
  lstm_model_destroy(&program->model);
  for (size_t i = 0; i < NUMBER_COUNT; i++) {
    matrix_destroy(&program->words[i]);
    matrix_destroy(&program->digits[i]);
  }
  dataset_destroy(&program->texts);
}

/**
 * Learn to read numbers, and say how well it went.
 *
 * @param int argc
 *   How many arguments there are, with the program's name.
 * @param char **argv
 *   The arguments. The first one after the name is the seed; without it, the seed is 1.
 *
 * @return int
 *   EXIT_SUCCESS when at least LEAST_RIGHT numbers are right; otherwise EXIT_FAILURE.
 */
int main(int argc, char **argv) {
  static struct program program = {0};
  const struct lstm_model_options options = {
    .input_size = strlen(LETTERS),
    .states_size = 32,
    .output_size = strlen(DIGITS),
    .output = LSTM_OUTPUT_CLASS,
  };
  uint64_t seed = (argc > 1) ? strtoull(argv[1], NULL, 10) : 1;
  struct prng prng = prng_start(seed);
  size_t right_count = 0;
  const char *reason = create_texts(&program);
  if (reason == NULL) {
    reason = create_examples(&program, &prng);
  }
  if (reason == NULL) {
    enum lstm_status status = lstm_model_create(&options, prng_uniform, &prng, &program.model);
    reason = (status == LSTM_OK) ? NULL : lstm_status_text(status);
  }
  if (reason == NULL) {
    reason = train(&program, &prng);
  }
  if (reason == NULL) {
    reason = test(&program, &right_count);
  }
  destroy_program(&program);
  if (reason != NULL) {
    fprintf(stderr, "%s\n", reason);
    return EXIT_FAILURE;
  }
  printf("%zu of %d numbers that it has never seen are right.\n", right_count, TEST_COUNT);
  return (right_count >= LEAST_RIGHT) ? EXIT_SUCCESS : EXIT_FAILURE;
}
