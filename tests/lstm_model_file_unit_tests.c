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
 * @file lstm_model_file_unit_tests.c
 * @brief The tests of the file of a model: what comes back, and which files are refused.
 */

/**
 * For symlink() and unlink(), which are POSIX and not C.
 */
#define _POSIX_C_SOURCE 200809L

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <allocator.h>
#include <filehelper.h>
#include <prng.h>
#include <test.h>
#include "../include/lstm.h"
#include "../src/lstm_log.h"
#include "../src/lstm_model.h"
#include "lstm_model_file_unit_tests.h"
#include "test_log.h"
#include "test_sequence.h"

/**
 * The files of these tests, in the folder of its own that each run has.
 */
#define TEST_PATH "model.json"
#define TEST_SECOND_PATH "model-saved-again.json"
#define TEST_UNFINISHED_PATH TEST_PATH ".unfinished"

/**
 * More rounds than any job here has requests for memory.
 */
#define MOST_ROUNDS 5000

/**
 * Room for the name of a check, and for the text of a small model.
 */
#define NAME_SIZE 128
#define TEXT_SIZE 1024

/**
 * How many members the file of a model has.
 */
#define MEMBER_COUNT 17

/**
 * A member of the file: its name and its value, as the file has them.
 */
struct file_member {

  /**
   * The name.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The value.
   *
   * @var const char *value.
   */
  const char *value;
};

/**
 * The members of a model with one input, one state and one output. Every number was written by
 * hand.
 */
static const struct file_member small_members[MEMBER_COUNT] = {
  {"format", "1"},
  {"input_size", "1"},
  {"states_size", "1"},
  {"output_size", "1"},
  {"output", "0"},
  {"learning_rate", "0.5"},
  {"gradient_limit", "0"},
  {"w_f", "[[0,0]]"},
  {"b_f", "[0]"},
  {"w_i", "[[0,0]]"},
  {"b_i", "[0]"},
  {"w_c", "[[1,0]]"},
  {"b_c", "[0]"},
  {"w_o", "[[0,0]]"},
  {"b_o", "[0]"},
  {"w_y", "[[2]]"},
  {"b_y", "[0.25]"},
};

/**
 * A value that makes a file wrong.
 */
struct wrong_value {

  /**
   * Which member has it, counted from 0.
   *
   * @var int index.
   */
  int index;

  /**
   * The value.
   *
   * @var const char *value.
   */
  const char *value;

  /**
   * The words with which the message begins.
   *
   * @var const char *reason.
   */
  const char *reason;
};

/**
 * The beginnings of the messages.
 */
#define NUMBER_REASON "The file needs a number with this name"
#define WHOLE_REASON "The file needs a whole number with this name"
#define MATRIX_REASON "The file needs a matrix that fits the model's sizes"
#define LIST_REASON "The file needs a list of numbers that fits the model's sizes"
#define READ_REASON "The file can't be read"
#define COUNT_REASON "The model in the file has a member that this version"

/**
 * The wrong values, one for each kind of mistake.
 */
static const struct wrong_value wrong_values[] = {
  {0, "2", "The model in the file has a format"},
  {0, "0", "The model in the file has a format"},
  {0, "1.5", WHOLE_REASON ": format"},
  {0, "\"1\"", WHOLE_REASON ": format"},
  {1, "2", MATRIX_REASON ", with this name: w_f"},
  {1, "0", MATRIX_REASON ", with this name: w_f"},
  {1, "-1", WHOLE_REASON ": input_size"},
  {1, "2147483648", WHOLE_REASON ": input_size"},
  {1, "2147483647", MATRIX_REASON ", with this name: w_f"},
  {2, "2", MATRIX_REASON ", with this name: w_f"},
  {2, "0", MATRIX_REASON ", with this name: w_f"},
  {2, "null", WHOLE_REASON ": states_size"},
  {3, "2", MATRIX_REASON ", with this name: w_y"},
  {3, "1.25", WHOLE_REASON ": output_size"},
  {4, "3", "The cell's kind of output isn't one of"},
  {4, "true", WHOLE_REASON ": output"},
  {5, "-0.5", "A cell's learning rate must be"},
  {5, "[0.5]", NUMBER_REASON ": learning_rate"},
  {5, "1e999", READ_REASON},
  {5, "NaN", READ_REASON},
  {6, "-1", "A model's gradient limit must be"},
  {6, "{}", NUMBER_REASON ": gradient_limit"},
  {7, "[[0],[0]]", MATRIX_REASON ", with this name: w_f"},
  {7, "[[0,0],[0]]", MATRIX_REASON ", with this name: w_f"},
  {7, "[[0,null]]", MATRIX_REASON ", with this name: w_f"},
  {7, "[0,0]", MATRIX_REASON ", with this name: w_f"},
  {7, "[]", MATRIX_REASON ", with this name: w_f"},
  {7, "0", MATRIX_REASON ", with this name: w_f"},
  {8, "[]", LIST_REASON ", with this name: b_f"},
  {8, "[[0]]", LIST_REASON ", with this name: b_f"},
  {8, "0", LIST_REASON ", with this name: b_f"},
};

/**
 * Write the text of the small model, with one member left out or with another value.
 *
 * @param char *text
 *   Where it is written, TEXT_SIZE bytes.
 * @param int index
 *   Which member, counted from 0, or -1 for none.
 * @param const char *value
 *   Its value, or NULL to leave the member out.
 */
static void write_small_text(char *text, int index, const char *value) {
  size_t length = 0;
  const char *separator = "{";
  for (int i = 0; i < MEMBER_COUNT; i++) {
    const char *member_value = (i == index) ? value : small_members[i].value;
    if (member_value != NULL) {
      int written = snprintf(&text[length], TEXT_SIZE - length, "%s\"%s\":%s", separator, small_members[i].name, member_value);
      length += (size_t)written;
      separator = ",";
    }
  }
  (void)snprintf(&text[length], TEXT_SIZE - length, "}");
}

/**
 * Write a text into a file, and open it as a model.
 *
 * @param const char *text
 *   The text.
 *
 * @return struct lstm_model*
 *   What lstm_model_open() gives.
 */
static struct lstm_model* open_text(const char *text) {
  if (file_put_contents(TEST_PATH, text) != 0) {
    (void)unit_test_report("the file of a model", 0, "the test can write it");
    return NULL;
  }
  return lstm_model_open(TEST_PATH);
}

/**
 * Check that a text is refused as a model.
 *
 * @param const char *name
 *   What is wrong with it.
 * @param const char *text
 *   The text.
 * @param const char *reason
 *   The words with which the message begins.
 *
 * @return int
 *   The number of failed checks.
 */
static int expect_refused_text(const char *name, const char *text, const char *reason) {
  struct lstm_model *model = open_text(text);
  int failures = test_log_expect(name, model == NULL, reason);
  lstm_model_destroy(model);
  return failures;
}

/**
 * Create a model, and train it a few times, so that its weights have all their digits.
 *
 * @param enum lstm_output output
 *   The kind of output.
 * @param struct matrix *const *input
 *   A sequence with 2 columns.
 * @param struct matrix *const *expected
 *   Its expected output, with 3 columns.
 *
 * @return struct lstm_model*
 *   The model; otherwise NULL.
 */
static struct lstm_model* create_trained_model(enum lstm_output output, struct matrix *const *input, struct matrix *const *expected) {
  const struct lstm_model_options options = {.input_size = 2, .states_size = 4, .output_size = 3, .output = output, .learning_rate = 0.1, .gradient_limit = 0.7};
  struct prng *prng = prng_create(90);
  struct lstm_model *model = (prng == NULL) ? NULL : lstm_model_create(&options, test_uniform, prng);
  prng_destroy(prng);
  int status = (model == NULL) ? 1 : 0;
  for (int update = 0; update < 5 && status == 0; update++) {
    status = lstm_model_train(model, input, expected, 1, NULL);
  }
  if (status != 0) {
    lstm_model_destroy(model);
    return NULL;
  }
  return model;
}

/**
 * Compare two models: their options, their weights, what they predict, and what they learn.
 *
 * @param const char *name
 *   What is compared.
 * @param struct lstm_model *first
 *   The one. Both are trained once more here.
 * @param struct lstm_model *second
 *   The other.
 * @param struct matrix *const *input
 *   A sequence.
 * @param struct matrix *const *expected
 *   Its expected output.
 *
 * @return int
 *   The number of failed checks.
 */
static int compare_models(const char *name, struct lstm_model *first, struct lstm_model *second, struct matrix *const *input, struct matrix *const *expected) {
  int is_same = first->cell->output_kind == second->cell->output_kind && first->cell->learning_rate == second->cell->learning_rate;
  int failures = unit_test_report(name, is_same != 0 && first->gradient_limit == second->gradient_limit, "the options are the same");
  is_same = test_params_are_same(first->cell->params, second->cell->params);
  failures += unit_test_report(name, is_same, "the weights are the same, bit for bit");
  struct matrix *first_output = lstm_model_predict(first, input[0]);
  struct matrix *second_output = lstm_model_predict(second, input[0]);
  if (first_output != NULL && second_output != NULL) {
    failures += unit_test_identical(name, first_output->items, second_output->items, (size_t)first_output->rows * 3);
  } else {
    failures += unit_test_report(name, 0, "both predict");
  }
  matrix_destroy(first_output);
  matrix_destroy(second_output);

  // One more update.
  double first_loss = 0.0;
  double second_loss = 1.0;
  int status = lstm_model_train(first, input, expected, 1, &first_loss);
  status += lstm_model_train(second, input, expected, 1, &second_loss);
  is_same = test_params_are_same(first->cell->params, second->cell->params);
  failures += unit_test_report(name, status == 0 && first_loss == second_loss && is_same != 0, "one more update gives the same loss and the same weights");
  return failures;
}

/**
 * Check that a saved and opened model is the same as before, and that it gives the same file.
 *
 * @param enum lstm_output output
 *   The kind of output.
 * @param const char *name
 *   Its name.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_round_trip(enum lstm_output output, const char *name) {
  static const double inputs[] = {0.3, -0.2, 0.9, 0.1, -0.7, 0.6};
  static const double answers[] = {0.0, 1.0, 0.0};
  struct matrix *input = matrix_from_array(inputs, 3, 2);
  struct matrix *expected = matrix_from_array(answers, 1, 3);
  struct lstm_model *model = (input == NULL || expected == NULL) ? NULL : create_trained_model(output, &input, &expected);
  int save_status = (model == NULL) ? 1 : lstm_model_save(model, TEST_PATH);
  struct lstm_model *opened = (save_status == 0) ? lstm_model_open(TEST_PATH) : NULL;
  int failures = unit_test_report(name, opened != NULL, "it is saved and opened");
  if (opened != NULL) {
    // The opened one gives the same file.
    save_status = lstm_model_save(opened, TEST_SECOND_PATH);
    char *first_text = file_get_contents(TEST_PATH);
    char *second_text = file_get_contents(TEST_SECOND_PATH);
    int is_same = first_text != NULL && second_text != NULL && strcmp(first_text, second_text) == 0;
    failures += unit_test_report(name, save_status == 0 && is_same != 0, "the opened one is saved as the same text");
    allocator_free(first_text);
    allocator_free(second_text);
    failures += compare_models(name, model, opened, &input, &expected);
  }
  lstm_model_destroy(opened);
  lstm_model_destroy(model);
  matrix_destroy(input);
  matrix_destroy(expected);
  return failures;
}

/**
 * Check a file that was written by hand: it is read as it says, and saved as the same text. So a
 * change of the format doesn't stay unseen.
 *
 * With x = 0.5 at its only step, each gate is open by half, and the candidate is tanh(0.5). So the
 * cell state is tanh(0.5) / 2, the hidden state is tanh(tanh(0.5) / 2) / 2, and the output is twice
 * this, plus 0.25. A calculator with 30 digits gives 0.477033...
 *
 * @return int
 *   The number of failed checks.
 */
static int check_known_file(void) {
  char text[TEXT_SIZE];
  write_small_text(text, -1, NULL);
  struct lstm_model *model = open_text(text);
  struct matrix *input = matrix_create(1, 1);
  if (model == NULL || input == NULL) {
    lstm_model_destroy(model);
    matrix_destroy(input);
    return unit_test_report("a file written by hand", 0, "it can be opened");
  }
  input->items[0] = 0.5;
  struct matrix *output = lstm_model_predict(model, input);
  double value = (output == NULL) ? 0.0 : output->items[0];
  int failures = unit_test_value("a file written by hand: the output", value, 0.47703260871745430094, 1e-15);
  int status = lstm_model_save(model, TEST_SECOND_PATH);
  char *saved = file_get_contents(TEST_SECOND_PATH);
  failures += unit_test_report("a file written by hand", status == 0, "it is saved again");
  failures += unit_test_text("a file written by hand: the saved text", saved, text);
  allocator_free(saved);
  matrix_destroy(output);
  matrix_destroy(input);
  lstm_model_destroy(model);
  return failures;
}

/**
 * What version 1.0.0 wrote for a model that had learned a little, with one input, one state and one
 * output.
 */
static const char first_version_text[] = "{\"format\":1,\"input_size\":1,\"states_size\":1,\"output_size\":1,\"output\":1,\"learning_rate\":0.10000000000000001,\"gradient_limit\":0.33333333333333331,\"w_f\":[[0.44697113592646093,0.53887334672027121]],\"b_f\":[1.0002366276734342],\"w_i\":[[1.2421445941988267,1.3222177259811023]],\"b_i\":[0.001237346653906943],\"w_c\":[[0.47795596618097536,1.2487933658033941]],\"b_c\":[0.012982884800727935],\"w_o\":[[1.0476952385324088,1.0830535351504544]],\"b_o\":[0.0014003316189513156],\"w_y\":[[0.17371249605330027]],\"b_y\":[0.07626708331626092]}";

/**
 * Check that a file of version 1 is opened, and that the same bytes come out when the model is
 * saved again. Another order of the layers, of the members, or another way to write a number would
 * show here.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_first_version(void) {
  struct lstm_model *model = open_text(first_version_text);
  int failures = unit_test_report("a file of version 1", model != NULL, "it is opened");
  if (model == NULL) {
    return failures;
  }

  // Two numbers of the file, to see that the layers are at their places.
  const struct lstm_layer *layers = model->cell->params->layers;
  failures += unit_test_report("a file of version 1", layers[LSTM_CANDIDATE].weights->items[1] == 1.2487933658033941, "the candidate has its weights");
  failures += unit_test_report("a file of version 1", layers[LSTM_CELL_OUTPUT].bias->items[0] == 0.07626708331626092, "the output has its bias");
  int status = lstm_model_save(model, TEST_SECOND_PATH);
  char *saved = file_get_contents(TEST_SECOND_PATH);
  failures += unit_test_report("a file of version 1", status == 0, "its model is saved again");
  failures += unit_test_text("a file of version 1: the text that is saved again", saved, first_version_text);
  allocator_free(saved);
  lstm_model_destroy(model);
  return failures;
}

/**
 * Check that numbers at the ends of a double's range come back bit for bit.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_extreme_numbers(void) {
  static const double numbers[] = {DBL_MAX, -DBL_MAX, DBL_MIN, DBL_TRUE_MIN, -0.0, 1.0 / 3.0, 0.1, 1.0 + DBL_EPSILON};
  size_t count = sizeof(numbers) / sizeof(numbers[0]);
  const struct lstm_model_options options = {.input_size = (int)count - 1, .states_size = 1, .output_size = 1, .output = LSTM_OUTPUT_NUMBER, .learning_rate = DBL_TRUE_MIN, .gradient_limit = DBL_MAX};
  struct lstm_model *model = lstm_internal_model_create_zeros(&options);
  if (model == NULL) {
    return unit_test_report("numbers at the ends of the range", 0, "the model can be created");
  }
  for (size_t i = 0; i < count; i++) {
    model->cell->params->layers[LSTM_CANDIDATE].weights->items[i] = numbers[i];
  }
  int status = lstm_model_save(model, TEST_PATH);
  struct lstm_model *opened = (status == 0) ? lstm_model_open(TEST_PATH) : NULL;
  int is_same = opened != NULL && test_params_are_same(opened->cell->params, model->cell->params);
  int failures = unit_test_report("numbers at the ends of the range", is_same, "the weights come back bit for bit");
  is_same = opened != NULL && opened->cell->learning_rate == DBL_TRUE_MIN && opened->gradient_limit == DBL_MAX;
  failures += unit_test_report("numbers at the ends of the range", is_same, "the options too");
  lstm_model_destroy(opened);
  lstm_model_destroy(model);
  return failures;
}

/**
 * Check that a file is refused when it is cut, at whatever place.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_cut_files(void) {
  char text[TEXT_SIZE];
  write_small_text(text, -1, NULL);
  size_t length = strlen(text);
  int opened_count = 0;
  int silent_count = 0;
  while (length > 0) {
    length--;
    text[length] = '\0';
    struct lstm_model *model = open_text(text);
    opened_count += (model == NULL) ? 0 : 1;
    silent_count += test_log_take_one() ? 0 : 1;
    lstm_model_destroy(model);
  }
  write_small_text(text, -1, NULL);
  length = strlen(text);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "%d of %zu are opened, and %d refused without one message", opened_count, length, silent_count);
  return unit_test_report("a file that is cut at each place in turn", length > 200 && opened_count == 0 && silent_count == 0, name);
}

/**
 * Check that a file is refused when a member is missing, when it stands twice, and when another one
 * is there.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_members(void) {
  int failures = 0;
  char text[TEXT_SIZE];
  char name[NAME_SIZE];
  for (int i = 0; i < MEMBER_COUNT; i++) {
    const struct file_member *member = &small_members[i];

    // Five whole numbers come first, then two numbers, and then a matrix and a list take turns.
    const char *reason = WHOLE_REASON;
    if (i == 5 || i == 6) {
      reason = NUMBER_REASON;
    } else if (member->name[0] == 'w') {
      reason = MATRIX_REASON;
    } else if (member->name[0] == 'b') {
      reason = LIST_REASON;
    } else {
      // The reason is right already.
    }
    write_small_text(text, i, NULL);
    (void)snprintf(name, sizeof(name), "a file without %s", member->name);
    failures += expect_refused_text(name, text, reason);

    // The same member twice.
    char twice[NAME_SIZE];
    (void)snprintf(twice, sizeof(twice), "%s,\"%s\":%s", member->value, member->name, member->value);
    write_small_text(text, i, twice);
    (void)snprintf(name, sizeof(name), "a file with %s twice", member->name);
    failures += expect_refused_text(name, text, COUNT_REASON);
  }
  write_small_text(text, 0, "1,\"peephole\":1");
  failures += expect_refused_text("a file with an unknown member", text, COUNT_REASON);
  return failures;
}

/**
 * Check that wrong values and texts that aren't a model are refused.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_wrong_values(void) {
  int failures = 0;
  char text[TEXT_SIZE];
  char name[NAME_SIZE];
  for (size_t i = 0; i < sizeof(wrong_values) / sizeof(wrong_values[0]); i++) {
    const struct wrong_value *wrong = &wrong_values[i];
    write_small_text(text, wrong->index, wrong->value);
    (void)snprintf(name, sizeof(name), "%s with the value %s", small_members[wrong->index].name, wrong->value);
    failures += expect_refused_text(name, text, wrong->reason);
  }

  // Each matrix and each bias with another shape.
  for (int i = 7; i < MEMBER_COUNT; i++) {
    int is_matrix = (small_members[i].name[0] == 'w');
    const char *shape = (is_matrix != 0) ? "[[0,0,0]]" : "[0,0]";
    const char *reason = (is_matrix != 0) ? MATRIX_REASON : LIST_REASON;
    write_small_text(text, i, shape);
    (void)snprintf(name, sizeof(name), "%s with one number too many", small_members[i].name);
    failures += expect_refused_text(name, text, reason);
  }

  // Each matrix with one row too many, and each gate with one column too few. A gate has two
  // columns, and the output one.
  for (int i = 7; i < MEMBER_COUNT; i++) {
    const char *member = small_members[i].name;
    if (member[0] != 'w') {
      continue;
    }
    int is_gate = (strcmp(member, "w_y") != 0);
    write_small_text(text, i, (is_gate != 0) ? "[[0,0],[0,0]]" : "[[2],[2]]");
    (void)snprintf(name, sizeof(name), "%s with one row too many", member);
    failures += expect_refused_text(name, text, MATRIX_REASON);
    if (is_gate != 0) {
      write_small_text(text, i, "[[0]]");
      (void)snprintf(name, sizeof(name), "%s with one column too few", member);
      failures += expect_refused_text(name, text, MATRIX_REASON);
    }
  }

  // A list with one number too few. It needs a model with two states, and nothing behind the list
  // is read.
  const char *short_list = "{\"format\":1,\"input_size\":1,\"states_size\":2,\"output_size\":1,\"output\":0,\"learning_rate\":0,\"gradient_limit\":0,\"w_f\":[[0,0,0],[0,0,0]],\"b_f\":[0]}";
  failures += expect_refused_text("b_f with one number too few", short_list, LIST_REASON ", with this name: b_f");

  // Other JSON, and no JSON.
  failures += expect_refused_text("an empty file", "", READ_REASON);
  failures += expect_refused_text("a file without JSON", "a model", READ_REASON);
  failures += expect_refused_text("an empty object as a model", "{}", WHOLE_REASON ": format");
  failures += expect_refused_text("a list as a model", "[1,1,1]", WHOLE_REASON ": format");
  failures += expect_refused_text("a number", "1", WHOLE_REASON ": format");
  failures += expect_refused_text("null", "null", WHOLE_REASON ": format");
  return failures;
}

/**
 * Open a damaged text for unit_test_damaged_texts(): it is refused, or it is a model that works.
 *
 * @param const char *text
 *   The text, without a zero byte behind it.
 * @param size_t length
 *   Its length.
 * @param void *context
 *   Not read.
 *
 * @return int
 *   0 when it did right; otherwise 1.
 */
static int open_damaged_text(const char *text, size_t length, void *context) {
  (void)context;
  FILE *stream = fopen(TEST_PATH, "w");
  if (stream == NULL) {
    return 1;
  }
  size_t written = fwrite(text, 1, length, stream);
  if (fclose(stream) != 0 || written != length) {
    return 1;
  }
  struct lstm_model *model = lstm_model_open(TEST_PATH);
  if (model == NULL) {
    return 0;
  }

  // A changed digit can give another model. It has to be one that predicts.
  struct matrix *input = matrix_create(1, model->cell->input_size);
  struct matrix *output = (input == NULL) ? NULL : lstm_model_predict(model, input);
  int status = (output == NULL) ? 1 : 0;
  matrix_destroy(input);
  matrix_destroy(output);
  lstm_model_destroy(model);
  return status;
}

/**
 * Check every small damage of a file.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_damaged_files(void) {
  char text[TEXT_SIZE];
  write_small_text(text, -1, NULL);
  size_t length = strlen(text);
  return unit_test_damaged_texts("the file of a model", text, length, open_damaged_text, NULL);
}

/**
 * Check what can't be saved or opened, and that an earlier file stays as it was.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_refused_files(void) {
  char text[TEXT_SIZE];
  write_small_text(text, -1, NULL);
  struct lstm_model *model = open_text(text);
  if (model == NULL) {
    return unit_test_report("what can't be saved", 0, "the model can be opened");
  }
  int status = lstm_model_save(NULL, TEST_PATH);
  int failures = test_log_expect("saving without a model", status, "Saving a model needs");
  status = lstm_model_save(model, NULL);
  failures += test_log_expect("saving without a path", status, "Saving a model needs");
  status = lstm_model_save(model, "nowhere/model.json");
  failures += test_log_expect("saving in a folder that isn't there", status, "The file can't be written");

  // A path that is longer than the message.
  char long_path[LSTM_MESSAGE_SIZE + 1];
  (void)memset(long_path, 'a', sizeof(long_path));
  (void)memcpy(long_path, "nowhere/", 8);
  long_path[LSTM_MESSAGE_SIZE] = '\0';
  status = lstm_model_save(model, long_path);
  failures += test_log_expect_cut("saving at a very long path", status, "The file can't be written");

  // A disk that is full from the first byte on.
  int link_status = symlink("/dev/full", TEST_UNFINISHED_PATH);
  model->cell->params->layers[LSTM_CELL_OUTPUT].bias->items[0] = 7.0;
  status = (link_status == 0) ? lstm_model_save(model, TEST_PATH) : 0;
  failures += test_log_expect("saving on a full disk", status, "The file can't be written");
  (void)unlink(TEST_UNFINISHED_PATH); // It is gone already when the library did right.

  // A number that JSON can't write.
  model->cell->params->layers[LSTM_CELL_OUTPUT].bias->items[0] = (double)NAN;
  status = lstm_model_save(model, TEST_PATH);
  failures += test_log_expect("saving a weight that isn't a number", status, "There is no text for the file");
  char *kept = file_get_contents(TEST_PATH);
  failures += unit_test_text("the earlier file", kept, text);
  allocator_free(kept);
  lstm_model_destroy(model);

  // Files that can't be opened.
  model = lstm_model_open(NULL);
  failures += test_log_expect("opening without a path", model == NULL, "Opening a model needs");
  lstm_model_destroy(model);
  model = lstm_model_open("nowhere.json");
  failures += test_log_expect("opening a file that isn't there", model == NULL, READ_REASON);
  lstm_model_destroy(model);
  model = lstm_model_open(".");
  failures += test_log_expect("opening a folder", model == NULL, READ_REASON);
  lstm_model_destroy(model);
  return failures;
}

/**
 * Open the small model, and save it again.
 *
 * @param void *context
 *   Not read.
 *
 * @return enum allocator_job_result
 *   How it ended.
 */
static enum allocator_job_result open_and_save(void *context) {
  (void)context;
  struct lstm_model *model = lstm_model_open(TEST_PATH);
  if (model == NULL) {
    return ALLOCATOR_JOB_FAILED;
  }
  int status = lstm_model_save(model, TEST_SECOND_PATH);
  lstm_model_destroy(model);
  return (status != 0) ? ALLOCATOR_JOB_FAILED : ALLOCATOR_JOB_DONE;
}

/**
 * Check that each request for memory that fails is noticed, and that nothing is left then.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_missing_memory(void) {
  char text[TEXT_SIZE];
  write_small_text(text, -1, NULL);
  if (file_put_contents(TEST_PATH, text) != 0) {
    return unit_test_report("opening and saving without enough memory", 0, "the test can write the file");
  }
  struct allocator_counter *counter = allocator_counter_of_program();
  const struct allocator_counter_job job = {.run = open_and_save, .request_count = 0, .most_rounds = MOST_ROUNDS};
  char report_text[ALLOCATOR_COUNTER_TEXT_SIZE];
  int is_right = allocator_counter_fail_both_ways(counter, &job, report_text, sizeof(report_text));
  return unit_test_report("opening and saving a model", is_right, report_text);
}

/** {@inheritdoc} */
int run_lstm_model_file_unit_tests(void) {
  int failures = check_round_trip(LSTM_OUTPUT_NUMBER, "a model of numbers");
  failures += check_round_trip(LSTM_OUTPUT_YES_NO, "a model of a yes or no");
  failures += check_round_trip(LSTM_OUTPUT_CLASS, "a model of classes");
  failures += check_known_file();
  failures += check_first_version();
  failures += check_extreme_numbers();
  failures += check_damaged_files();
  failures += check_missing_memory();
  if (test_log_start() != 0) {
    return EXIT_FAILURE;
  }
  failures += check_cut_files();
  failures += check_members();
  failures += check_wrong_values();
  failures += check_refused_files();
  test_log_stop();

  // A file that stays is found when main() leaves the folder.
  (void)unlink(TEST_PATH);
  (void)unlink(TEST_SECOND_PATH);
  return (failures == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
