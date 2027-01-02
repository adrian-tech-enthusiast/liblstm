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
 * @file model_file_unit_tests.c
 * @brief The tests of a model in a file: saving, opening, and every kind of file that is no model.
 */

/**
 * For symlink() and unlink(), which are POSIX and not C.
 */
#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include <allocator_counter.h>
#include <allocator_counter_failures.h>
#include <json_file.h>
#include <num.h>
#include <test.h>
#include <test_damaged_texts.h>
#include <test_files.h>
#include <test_surroundings.h>
#include "model_file_unit_tests.h"
#include "samples.h"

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
 * What the library says when there is no memory.
 */
#define MEMORY_REASON "there is not enough memory"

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
 * Write the text of the small model, with one member left out or with another value.
 *
 * @param char *text_out
 *   Receives the text, TEXT_SIZE bytes.
 * @param size_t index
 *   Which member, or MEMBER_COUNT for none.
 * @param const char *value
 *   Its value, or NULL to leave the member out.
 */
static void write_small_text(char *text_out, size_t index, const char *value) {
  size_t length = 0;
  const char *separator = "{";
  for (size_t i = 0; i < MEMBER_COUNT; i++) {
    const char *member_value = (i == index) ? value : small_members[i].value;
    if (member_value != NULL) {
      int written = snprintf(&text_out[length], TEXT_SIZE - length, "%s\"%s\":%s", separator, small_members[i].name, member_value);
      length += (size_t)written;
      separator = ",";
    }
  }
  (void)snprintf(&text_out[length], TEXT_SIZE - length, "}"); // Every text of this file is shorter than TEXT_SIZE.
}

/**
 * Write a text into a file, and open it as a model.
 *
 * @param const char *text
 *   The text.
 * @param struct lstm_error *error
 *   Receives the reason of a refusal. It may be NULL.
 *
 * @return struct lstm_model*
 *   The model, or NULL.
 */
static struct lstm_model* open_text(const char *text, struct lstm_error *error) {
  struct lstm_model *model = NULL;
  if (unit_test_write_text(TEST_PATH, text) != 0) {
    return NULL;
  }
  enum lstm_status status = lstm_model_open(TEST_PATH, LSTM_NO_LIMIT, &model, error);
  return (status == LSTM_OK) ? model : NULL;
}

/**
 * Check that a text is refused as a model.
 *
 * @param const char *name
 *   What is wrong with it.
 * @param const char *text
 *   The text.
 * @param const char *reason
 *   The reason that a program gets.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t refuse_text(const char *name, const char *text, const char *reason) {
  double number = 0.0;
  void *other = &number;
  struct lstm_model *model = other;
  struct lstm_error error = {.status = LSTM_OK};
  size_t failures = unit_test_write_text(TEST_PATH, text);
  enum lstm_status status = lstm_model_open(TEST_PATH, LSTM_NO_LIMIT, &model, &error);
  unit_test_begin_case(name);
  failures += sample_check_status("the status", status, LSTM_WRONG_FORM);
  failures += sample_check_status("the status of the error", error.status, LSTM_WRONG_FORM);
  failures += unit_test_null("the model", model);
  failures += unit_test_text("the reason", error.reason, reason);
  status = lstm_model_open(TEST_PATH, LSTM_NO_LIMIT, &model, NULL);
  failures += sample_check_status("the status without an error", status, LSTM_WRONG_FORM);
  unit_test_end_case();
  return failures;
}

/**
 * Create a model, and train it a few times, so that its weights have all their digits.
 *
 * @param enum lstm_output output
 *   The kind of output.
 * @param const struct lstm_example *example
 *   A sequence with 2 columns, and its expected output with 3.
 *
 * @return struct lstm_model*
 *   The model; NULL when a training was refused.
 */
static struct lstm_model* create_trained_model(enum lstm_output output, const struct lstm_example *example) {
  const struct lstm_model_options options = {.input_size = 2, .states_size = 4, .output_size = 3, .output = output, .learning_rate = 0.1, .gradient_limit = 0.7};
  struct lstm_model *model = sample_create_model(&options, 90);
  enum lstm_status status = LSTM_OK;
  for (size_t update = 0; update < 5 && status == LSTM_OK; update++) {
    status = lstm_model_train(model, example, 1, NULL);
  }
  if (status != LSTM_OK) {
    lstm_model_destroy(&model);
  }
  return model;
}

/**
 * Compare a model with the one that came back from its file: the options, the weights, what they
 * predict, and what they learn.
 *
 * @param struct lstm_model *model
 *   The model. Both are trained once more here.
 * @param struct lstm_model *opened
 *   The one from the file.
 * @param const struct lstm_example *example
 *   A sequence with its expected output.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t compare_models(struct lstm_model *model, struct lstm_model *opened, const struct lstm_example *example) {
  const struct lstm_model_options options = lstm_model_options(model);
  const struct lstm_model_options opened_options = lstm_model_options(opened);
  bool is_same = (options.output == opened_options.output && options.learning_rate == opened_options.learning_rate && options.gradient_limit == opened_options.gradient_limit);
  size_t failures = unit_test_report("the options", "they are the same", is_same);
  struct sample_numbers weights = sample_model_weights(model);
  struct sample_numbers opened_weights = sample_model_weights(opened);
  failures += unit_test_size("the number of weights", opened_weights.count, weights.count);
  failures += unit_test_identical("the weights", opened_weights.items, weights.items, weights.count);
  struct matrix *output = NULL;
  struct matrix *opened_output = NULL;
  enum lstm_status status = lstm_model_predict(model, example->input, &output);
  enum lstm_status opened_status = lstm_model_predict(opened, example->input, &opened_output);
  failures += unit_test_report("the two models", "both predict", status == LSTM_OK && opened_status == LSTM_OK);
  failures += unit_test_report("the two predictions", "they are there", output != NULL && opened_output != NULL);
  if (output != NULL && opened_output != NULL) {
    failures += unit_test_identical("the prediction", opened_output->items, output->items, output->row_count * output->column_count);
  }
  matrix_destroy(&output);
  matrix_destroy(&opened_output);

  // One more update.
  double loss = 0.0;
  double opened_loss = 1.0;
  status = lstm_model_train(model, example, 1, &loss);
  opened_status = lstm_model_train(opened, example, 1, &opened_loss);
  weights = sample_model_weights(model);
  opened_weights = sample_model_weights(opened);
  failures += unit_test_report("the two models", "both learn", status == LSTM_OK && opened_status == LSTM_OK);
  failures += unit_test_value("the loss of one more update", opened_loss, loss);
  return failures + unit_test_identical("the weights after one more update", opened_weights.items, weights.items, weights.count);
}

/**
 * Check that a saved and opened model is the same as before, and that it gives the same file.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_round_trips(void) {
  static const char *const names[] = {"a model of numbers", "a model of a yes or no", "a model of classes"};
  double steps[] = {0.3, -0.2, 0.9, 0.1, -0.7, 0.6};
  double answers[] = {0.0, 1.0, 0.0};
  const struct matrix input = {.items = steps, .row_count = 3, .column_count = 2};
  const struct matrix expected = {.items = answers, .row_count = 1, .column_count = 3};
  const struct lstm_example example = {.input = &input, .expected = &expected};
  size_t failures = 0;
  for (size_t output = 0; output < 3; output++) {
    struct lstm_model *model = create_trained_model((enum lstm_output)output, &example);
    struct lstm_model *opened = NULL;
    struct lstm_error error = {.reason = ""};
    enum lstm_status save_status = lstm_model_save(model, TEST_PATH, &error);
    enum lstm_status status = lstm_model_open(TEST_PATH, LSTM_NO_LIMIT, &opened, &error);
    enum lstm_status again_status = lstm_model_save(opened, TEST_SECOND_PATH, NULL);
    unit_test_begin_case(names[output]);
    failures += sample_check_status("saving it", save_status, LSTM_OK);
    failures += sample_check_status("opening it", status, LSTM_OK);
    failures += sample_check_status("saving the opened one", again_status, LSTM_OK);
    FILE *first = fopen(TEST_PATH, "r");
    FILE *second = fopen(TEST_SECOND_PATH, "r");
    failures += unit_test_report("the two files", "they are there", first != NULL && second != NULL);
    if (first != NULL && second != NULL) {
      failures += unit_test_streams("the two files", first, second);
      int first_result = fclose(first);
      int second_result = fclose(second);
      failures += unit_test_report("the two files", "they are closed", first_result == 0 && second_result == 0);
    }
    failures += unit_test_report("the two models", "they are there", model != NULL && opened != NULL);
    if (model != NULL && opened != NULL) {
      failures += compare_models(model, opened, &example);
    }
    unit_test_end_case();
    lstm_model_destroy(&opened);
    lstm_model_destroy(&model);
  }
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
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_known_file(void) {
  char text[TEXT_SIZE];
  write_small_text(text, MEMBER_COUNT, NULL);
  struct lstm_error error = {.reason = ""};
  struct lstm_model *model = open_text(text, &error);
  const struct lstm_model_options options = lstm_model_options(model);
  double number = 0.5;
  const struct matrix input = {.items = &number, .row_count = 1, .column_count = 1};
  struct matrix *output = NULL;
  enum lstm_status status = lstm_model_predict(model, &input, &output);
  enum lstm_status save_status = lstm_model_save(model, TEST_SECOND_PATH, &error);
  double value = (output == NULL) ? (double)NAN : output->items[0];
  struct unit_test_tolerance tolerance = unit_test_within(1e-15);
  size_t failures = unit_test_text("a file written by hand: the reason of a refusal", error.reason, "");
  failures += sample_check_status("a file written by hand: the status of a prediction", status, LSTM_OK);
  failures += unit_test_close_value("a file written by hand: the output", tolerance, value, 0.47703260871745430094);
  failures += unit_test_value("a file written by hand: its limit of 0 is none", options.gradient_limit, PARAMETER_NO_LIMIT);
  failures += sample_check_status("a file written by hand: the status of saving it", save_status, LSTM_OK);
  failures += unit_test_file_text("a file written by hand: the saved text", TEST_SECOND_PATH, text);
  matrix_destroy(&output);
  lstm_model_destroy(&model);
  return failures;
}

/**
 * What version 1.0.0 wrote for a model that had learned a little, with one input, one state and one
 * output.
 */
static const char first_version_text[] = "{\"format\":1,\"input_size\":1,\"states_size\":1,\"output_size\":1,\"output\":1,\"learning_rate\":0.10000000000000001,\"gradient_limit\":0.33333333333333331,\"w_f\":[[0.44697113592646093,0.53887334672027121]],\"b_f\":[1.0002366276734342],\"w_i\":[[1.2421445941988267,1.3222177259811023]],\"b_i\":[0.001237346653906943],\"w_c\":[[0.47795596618097536,1.2487933658033941]],\"b_c\":[0.012982884800727935],\"w_o\":[[1.0476952385324088,1.0830535351504544]],\"b_o\":[0.0014003316189513156],\"w_y\":[[0.17371249605330027]],\"b_y\":[0.07626708331626092]}";

/**
 * The same model as it is saved today: the same numbers, each with no more digits than it needs.
 */
static const char today_text[] = "{\"format\":1,\"input_size\":1,\"states_size\":1,\"output_size\":1,\"output\":1,\"learning_rate\":0.1,\"gradient_limit\":0.3333333333333333,\"w_f\":[[0.4469711359264609,0.5388733467202712]],\"b_f\":[1.0002366276734342],\"w_i\":[[1.2421445941988267,1.3222177259811023]],\"b_i\":[0.001237346653906943],\"w_c\":[[0.47795596618097536,1.248793365803394]],\"b_c\":[0.012982884800727935],\"w_o\":[[1.0476952385324088,1.0830535351504544]],\"b_o\":[0.0014003316189513156],\"w_y\":[[0.17371249605330027]],\"b_y\":[0.07626708331626092]}";

/**
 * Check that the model in a file of version 1 predicts what version 2.3.1 predicts from it. The
 * last digit can differ: version 2 adds the bias at the end of a sum, and this one begins with it.
 *
 * @param struct lstm_model *model
 *   The model of the file.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_first_version_output(struct lstm_model *model) {
  static const double expected[] = {0.52339443204543024, 0.51921893242071471, 0.54251588639099291};
  double numbers[] = {0.5, -1.25, 2.0};
  const struct matrix input = {.items = numbers, .row_count = 3, .column_count = 1};
  struct matrix *output = NULL;
  enum lstm_status status = lstm_model_predict(model, &input, &output);
  size_t failures = sample_check_status("a file of version 1: the status of a prediction", status, LSTM_OK);
  failures += unit_test_report("a file of version 1: the prediction", "it is there", output != NULL);
  if (output != NULL) {
    struct unit_test_tolerance tolerance = unit_test_within(1e-15);
    failures += unit_test_close_array("a file of version 1: what version 2.3.1 predicts", tolerance, output->items, expected, 3);
  }
  matrix_destroy(&output);
  return failures;
}

/**
 * Check that a file of version 1 is opened, and that the same numbers come out when the model is
 * saved again. Another order of the layers or of the members would show here.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_first_version(void) {
  static const double numbers[] = {
    0.44697113592646093, 0.53887334672027121, 1.0002366276734342,
    1.2421445941988267, 1.3222177259811023, 0.001237346653906943,
    0.47795596618097536, 1.2487933658033941, 0.012982884800727935,
    1.0476952385324088, 1.0830535351504544, 0.0014003316189513156,
    0.17371249605330027, 0.07626708331626092,
  };
  struct lstm_error error = {.reason = ""};
  struct lstm_model *model = open_text(first_version_text, &error);
  size_t failures = unit_test_text("a file of version 1: the reason of a refusal", error.reason, "");
  if (model == NULL) {
    return failures + 1;
  }
  const struct sample_numbers weights = sample_model_weights(model);
  enum lstm_status status = lstm_model_save(model, TEST_SECOND_PATH, NULL);
  failures += unit_test_size("a file of version 1: its numbers", weights.count, sizeof(numbers) / sizeof(numbers[0]));
  failures += unit_test_identical("a file of version 1: each number", weights.items, numbers, weights.count);
  failures += sample_check_status("a file of version 1: saving it again", status, LSTM_OK);
  failures += unit_test_file_text("a file of version 1: the text that is saved again", TEST_SECOND_PATH, today_text);
  failures += check_first_version_output(model);
  lstm_model_destroy(&model);
  return failures;
}

/**
 * Check that numbers at the ends of a double's range come back bit for bit, and the limits that
 * aren't a number of the file.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_extreme_numbers(void) {
  static const double numbers[] = {DBL_MAX, -DBL_MAX, DBL_MIN, DBL_TRUE_MIN, -0.0, 1.0 / 3.0, 0.1, 1.0 + DBL_EPSILON};
  static const double limits[] = {DBL_MAX, PARAMETER_NO_LIMIT, 0.0};
  static const double opened_limits[] = {DBL_MAX, PARAMETER_NO_LIMIT, PARAMETER_NO_LIMIT};
  size_t count = sizeof(numbers) / sizeof(numbers[0]);
  size_t failures = 0;
  for (size_t i = 0; i < sizeof(limits) / sizeof(limits[0]); i++) {
    const struct lstm_model_options options = {.input_size = count - 1, .states_size = 1, .output_size = 1, .output = LSTM_OUTPUT_NUMBER, .learning_rate = DBL_TRUE_MIN, .gradient_limit = limits[i]};
    struct lstm_model *model = sample_create_model(&options, 1);
    const struct parameter_block candidate = sample_model_block(model, "cell, candidate, weight");
    num_copy(numbers, candidate.values, count);
    struct lstm_model *opened = NULL;
    enum lstm_status save_status = lstm_model_save(model, TEST_PATH, NULL);
    enum lstm_status status = lstm_model_open(TEST_PATH, LSTM_NO_LIMIT, &opened, NULL);
    const struct lstm_model_options opened_options = lstm_model_options(opened);
    unit_test_begin_numbered_case("numbers at the ends of the range, limit", i);
    failures += unit_test_report("the model", "it is saved and opened", save_status == LSTM_OK && status == LSTM_OK);
    failures += unit_test_report("the opened model", "it is there", opened != NULL);
    if (opened != NULL) {
      const struct sample_numbers weights = sample_model_weights(model);
      const struct sample_numbers opened_weights = sample_model_weights(opened);
      failures += unit_test_identical("its weights", opened_weights.items, weights.items, weights.count);
    }
    failures += unit_test_value("its learning rate", opened_options.learning_rate, DBL_TRUE_MIN);
    failures += unit_test_value("its limit", opened_options.gradient_limit, opened_limits[i]);
    unit_test_end_case();
    lstm_model_destroy(&opened);
    lstm_model_destroy(&model);
  }
  return failures;
}

/**
 * Check that a file is refused when it is cut, at whatever place.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_cut_files(void) {
  char text[TEXT_SIZE];
  write_small_text(text, MEMBER_COUNT, NULL);
  size_t length = strlen(text);
  size_t right_count = 0;
  for (size_t cut = 0; cut < length; cut++) {
    text[length - 1 - cut] = '\0';
    struct lstm_error error = {.status = LSTM_OK};
    struct lstm_model *model = open_text(text, &error);

    // A text that ends too early has a place where something is missing.
    bool has_place = (error.line == 1 && error.column > 0);
    right_count += (model == NULL && error.status == LSTM_WRONG_FORM && has_place) ? 1 : 0;
    lstm_model_destroy(&model);
  }
  size_t failures = unit_test_report("a file that is cut", "it is long enough to tell something", length > 200);
  return failures + unit_test_size("a file that is cut at each place in turn: the refusals with a place", right_count, length);
}

/**
 * Check that a file is refused when a member is missing, when it stands twice, and when another one
 * is there.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_members(void) {
  size_t failures = 0;
  char text[TEXT_SIZE];
  char name[NAME_SIZE];
  char reason[NAME_SIZE];
  for (size_t i = 0; i < MEMBER_COUNT; i++) {
    const struct file_member *member = &small_members[i];
    write_small_text(text, i, NULL);
    (void)snprintf(name, sizeof(name), "a file without %s", member->name); // The longest name has 14 letters.
    (void)snprintf(reason, sizeof(reason), "the member \"%s\" is missing", member->name); // The longest name has 14 letters.
    failures += refuse_text(name, text, reason);

    // The same member twice.
    char twice[NAME_SIZE];
    (void)snprintf(twice, sizeof(twice), "%s,\"%s\":%s", member->value, member->name, member->value); // No value is longer than 8 bytes.
    write_small_text(text, i, twice);
    (void)snprintf(name, sizeof(name), "a file with %s twice", member->name); // The longest name has 14 letters.
    (void)snprintf(reason, sizeof(reason), "the member \"%s\" is there twice", member->name); // The longest name has 14 letters.
    failures += refuse_text(name, text, reason);
  }
  write_small_text(text, 0, "1,\"peephole\":1");
  failures += refuse_text("a file with an unknown member", text, "the member \"peephole\" is unknown");

  // A name can't move the cursor of a terminal, or begin a line of its own: each control character
  // is a space in the reason.
  write_small_text(text, 0, "1,\"peep\\nhole\\u001b[2K\":1");
  return failures + refuse_text("a file with an unknown member with control characters", text, "the member \"peep hole [2K\" is unknown");
}

/**
 * A value that makes a file wrong.
 */
struct wrong_value {

  /**
   * Which member has it, counted from 0.
   *
   * @var size_t index.
   */
  size_t index;

  /**
   * The value.
   *
   * @var const char *value.
   */
  const char *value;

  /**
   * The reason that a program gets.
   *
   * @var const char *reason.
   */
  const char *reason;
};

/**
 * The reasons that several values have.
 */
#define GATE_REASON "w_f: the matrix doesn't fit the sizes in the file"
#define OUTPUT_REASON "w_y: the matrix doesn't fit the sizes in the file"
#define WIDE_REASON "row 1: the number of elements is 3, and 2 is needed"
#define NARROW_REASON "row 1: the number of elements is 1, and 2 is needed"
#define HIGH_REASON "the number of rows is 2, and 1 is needed"
#define LONG_REASON "the number of elements is 2, and 1 is needed"

/**
 * The wrong values: one for each kind of mistake, and then each matrix and each bias with another
 * shape.
 */
static const struct wrong_value wrong_values[] = {
  {0, "2", "the model in the file has a format that this version of the library doesn't know"},
  {0, "0", "the member \"format\" is below 1"},
  {0, "1.5", "the member \"format\" isn't a whole number"},
  {0, "\"1\"", "the member \"format\" isn't a number"},
  {1, "2", GATE_REASON},
  {1, "0", "the member \"input_size\" is below 1"},
  {1, "-1", "the member \"input_size\" is below 1"},
  {1, "2147483648", GATE_REASON},
  {1, "18446744073709551615", "the member \"input_size\" is above 9007199254740991"},
  {2, "2", GATE_REASON},
  {2, "0", "the member \"states_size\" is below 1"},
  {2, "null", "the member \"states_size\" isn't a number"},
  {3, "2", OUTPUT_REASON},
  {3, "0", "the member \"output_size\" is below 1"},
  {3, "1.25", "the member \"output_size\" isn't a whole number"},
  {4, "3", "the member \"output\" is above 2"},
  {4, "-1", "the member \"output\" is below 0"},
  {4, "true", "the member \"output\" isn't a number"},
  {5, "-0.5", "the member \"learning_rate\" is below 0"},
  {5, "[0.5]", "the member \"learning_rate\" isn't a number"},
  {5, "1e999", "the number is too large for a double"},
  {5, "NaN", "a value is expected here"},
  {6, "-1", "the member \"gradient_limit\" is below 0"},
  {6, "{}", "the member \"gradient_limit\" isn't a number"},
  {7, "[[0],[0]]", GATE_REASON},
  {7, "[[0,0],[0]]", GATE_REASON},
  {7, "[[0,null]]", "w_f: row 1: element 2 is no finite number"},
  {7, "[0,0]", GATE_REASON},
  {7, "[]", GATE_REASON},
  {7, "0", "the member \"w_f\" isn't an array"},
  {8, "[]", "b_f: there are no elements"},
  {8, "[[0]]", "b_f: element 1 is no finite number"},
  {8, "0", "the member \"b_f\" isn't an array"},
  {7, "[[0,0,0]]", GATE_REASON},
  {7, "[[0,0],[0,0]]", GATE_REASON},
  {7, "[[0]]", GATE_REASON},
  {8, "[0,0]", "b_f: " LONG_REASON},
  {9, "[[0,0,0]]", "w_i: " WIDE_REASON},
  {9, "[[0,0],[0,0]]", "w_i: " HIGH_REASON},
  {9, "[[0]]", "w_i: " NARROW_REASON},
  {10, "[0,0]", "b_i: " LONG_REASON},
  {11, "[[0,0,0]]", "w_c: " WIDE_REASON},
  {11, "[[0,0],[0,0]]", "w_c: " HIGH_REASON},
  {11, "[[0]]", "w_c: " NARROW_REASON},
  {12, "[0,0]", "b_c: " LONG_REASON},
  {13, "[[0,0,0]]", "w_o: " WIDE_REASON},
  {13, "[[0,0],[0,0]]", "w_o: " HIGH_REASON},
  {13, "[[0]]", "w_o: " NARROW_REASON},
  {14, "[0,0]", "b_o: " LONG_REASON},
  {15, "[[2,2]]", OUTPUT_REASON},
  {15, "[[2],[2]]", OUTPUT_REASON},
  {16, "[0,0]", "b_y: " LONG_REASON},
};

/**
 * Check that wrong values and texts that aren't a model are refused.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_wrong_values(void) {
  size_t failures = 0;
  char text[TEXT_SIZE];
  char name[NAME_SIZE];
  for (size_t i = 0; i < sizeof(wrong_values) / sizeof(wrong_values[0]); i++) {
    const struct wrong_value *wrong = &wrong_values[i];
    write_small_text(text, wrong->index, wrong->value);
    (void)snprintf(name, sizeof(name), "%s with the value %s", small_members[wrong->index].name, wrong->value); // Both are short.
    failures += refuse_text(name, text, wrong->reason);
  }

  // A list with one number too few. It needs a model with two states.
  const char *short_list = "{\"format\":1,\"input_size\":1,\"states_size\":2,\"output_size\":1,\"output\":0,\"learning_rate\":0,\"gradient_limit\":0,\"w_f\":[[0,0,0],[0,0,0]],\"b_f\":[0],\"w_i\":[[0,0,0],[0,0,0]],\"b_i\":[0,0],\"w_c\":[[0,0,0],[0,0,0]],\"b_c\":[0,0],\"w_o\":[[0,0,0],[0,0,0]],\"b_o\":[0,0],\"w_y\":[[0,0]],\"b_y\":[0]}";
  failures += refuse_text("b_f with one number too few", short_list, "b_f: the number of elements is 1, and 2 is needed");

  // Other JSON, and no JSON.
  failures += refuse_text("an empty file", "", "a value is expected here");
  failures += refuse_text("a file without JSON", "a model", "a value is expected here");
  failures += refuse_text("an empty object as a model", "{}", "the member \"format\" is missing");
  failures += refuse_text("a list as a model", "[1,1,1]", "the value isn't an object");
  failures += refuse_text("a number as a model", "1", "the value isn't an object");
  return failures + refuse_text("null as a model", "null", "the value isn't an object");
}

/**
 * Open a damaged text for unit_test_damaged_texts(): it is refused, or it is a model that works.
 *
 * @param const char *text
 *   The text, without a zero byte behind it.
 * @param size_t length
 *   Its length.
 * @param void *context
 *   The number of refusals without a reason, a size_t.
 *
 * @return bool
 *   True when it did right.
 */
static bool open_damaged_text(const char *text, size_t length, void *context) {
  size_t *silent_count = context;
  if (unit_test_write_bytes(TEST_PATH, text, length) != 0) {
    return false;
  }
  struct lstm_model *model = NULL;
  struct lstm_error error = {.reason = ""};
  enum lstm_status status = lstm_model_open(TEST_PATH, LSTM_NO_LIMIT, &model, &error);
  if (status != LSTM_OK) {
    *silent_count += (error.reason[0] == '\0' || error.status != status) ? 1 : 0;
    return status == LSTM_WRONG_FORM && model == NULL;
  }

  // A changed digit can give another model. It has to be one that predicts.
  double zeros[16] = {0.0};
  const struct lstm_model_options options = lstm_model_options(model);
  const struct matrix input = {.items = zeros, .row_count = 1, .column_count = options.input_size};
  struct matrix *output = NULL;
  status = lstm_model_predict(model, &input, &output);
  matrix_destroy(&output);
  lstm_model_destroy(&model);
  return options.input_size <= 16 && status == LSTM_OK;
}

/**
 * Check every small damage of a file.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_damaged_files(void) {
  char text[TEXT_SIZE];
  write_small_text(text, MEMBER_COUNT, NULL);
  size_t length = strlen(text);
  size_t silent_count = 0;
  size_t failures = unit_test_damaged_texts("the file of a model", text, length, open_damaged_text, &silent_count);
  return failures + unit_test_size("the damaged files that are refused without a reason", silent_count, 0);
}

/**
 * Check what can't be saved, and that an earlier file stays as it was.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_refused_saves(void) {
  char text[TEXT_SIZE];
  write_small_text(text, MEMBER_COUNT, NULL);
  struct lstm_model *model = open_text(text, NULL);
  const struct parameter_block bias = sample_model_block(model, "output, bias");
  struct lstm_error error = {.reason = ""};
  enum lstm_status status = lstm_model_save(NULL, TEST_PATH, &error);
  size_t failures = sample_check_status("saving without a model: the status", status, LSTM_BAD_ARGUMENT);
  failures += unit_test_text("saving without a model: the reason", error.reason, "the model or the path is NULL");
  status = lstm_model_save(model, NULL, &error);
  failures += sample_check_status("saving without a path: the status", status, LSTM_BAD_ARGUMENT);
  failures += unit_test_text("saving without a path: the reason", error.reason, "the model or the path is NULL");
  status = lstm_model_save(model, NULL, NULL);
  failures += sample_check_status("saving without a path and an error: the status", status, LSTM_BAD_ARGUMENT);
  status = lstm_model_save(model, "nowhere/model.json", &error);
  failures += sample_check_status("saving in a folder that isn't there: the status", status, LSTM_WRITE_FAILED);
  failures += sample_check_status("saving in a folder that isn't there: the status of the error", error.status, LSTM_WRITE_FAILED);
  failures += unit_test_int("saving in a folder that isn't there: the number of the system", error.system_error, ENOENT);

  // A number that JSON can't write.
  bias.values[0] = (double)NAN;
  status = lstm_model_save(model, TEST_PATH, &error);
  failures += sample_check_status("saving a weight that isn't a number: the status", status, LSTM_RESULT_NOT_FINITE);
  failures += unit_test_int("saving a weight that isn't a number: the number of the system", error.system_error, 0);
  failures += unit_test_file_text("the earlier file after a weight that isn't a number", TEST_PATH, text);

  // Something else stands where the unfinished file goes, and it leads to a disk that is full. So
  // the earlier file stays, or the right one takes its place.
  bias.values[0] = 0.25;
  int link_status = symlink("/dev/full", TEST_UNFINISHED_PATH);
  status = lstm_model_save(model, TEST_PATH, &error);
  failures += unit_test_int("a full disk: the link", link_status, 0);
  failures += unit_test_report("a full disk", "the model is saved, or refused with the right status", status == LSTM_OK || status == LSTM_WRITE_FAILED);
  failures += unit_test_file_text("the file of the model after a full disk", TEST_PATH, text);
  (void)unlink(TEST_UNFINISHED_PATH); // It is gone already when the library did right.
  lstm_model_destroy(&model);
  return failures;
}

/**
 * A model that is saved while no file may grow.
 */
struct saving {

  /**
   * The model.
   *
   * @var const struct lstm_model *model.
   */
  const struct lstm_model *model;

  /**
   * How it ended.
   *
   * @var enum lstm_status status.
   */
  enum lstm_status status;

  /**
   * Why.
   *
   * @var struct lstm_error error.
   */
  struct lstm_error error;
};

/**
 * Save a model, for unit_test_with_file_limit().
 *
 * @param void *context
 *   The struct saving.
 */
static void save_model(void *context) {
  struct saving *saving = context;
  saving->status = lstm_model_save(saving->model, TEST_PATH, &saving->error);
}

/**
 * Check a disk that is full in the middle of the file: the earlier one stays as it was.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_full_disk(void) {
  char text[TEXT_SIZE];
  write_small_text(text, MEMBER_COUNT, NULL);
  struct lstm_model *model = open_text(text, NULL);
  const struct parameter_block bias = sample_model_block(model, "output, bias");
  bias.values[0] = 7.0;
  struct saving saving = {.model = model, .status = LSTM_OK};
  size_t failures = unit_test_with_file_limit(100, save_model, &saving);
  failures += sample_check_status("a disk that is full in the middle: the status", saving.status, LSTM_WRITE_FAILED);
  failures += unit_test_int("a disk that is full in the middle: the number of the system", saving.error.system_error, EFBIG);
  failures += unit_test_file_text("the earlier file after a disk that was full", TEST_PATH, text);
  enum unit_test_find_status unfinished = unit_test_find_file(TEST_UNFINISHED_PATH);
  failures += unit_test_report("a disk that is full in the middle", "no unfinished file is left", unfinished == UNIT_TEST_NOT_FOUND);
  lstm_model_destroy(&model);
  return failures;
}

/**
 * Whether the disk of these tests refuses to sync the folder of a new file.
 */
static bool is_folder_refused;

/**
 * Save a tree as libjson does it, under the name that the linker gives its function.
 *
 * @param const struct json *node
 *   The tree.
 * @param const char *path
 *   The path of the file.
 * @param struct json_error *error
 *   Receives the reason of a refusal. It can be NULL.
 *
 * @return enum json_status
 *   JSON_OK when the file is on the disk. Otherwise why not.
 */
enum json_status __real_json_save(const struct json *node, const char *path, struct json_error *error);

/**
 * Take the place of json_save(): it does the same. When the folder is refused, it gives the answer
 * of libjson for that, after the file is written.
 *
 * @param const struct json *node
 *   The tree.
 * @param const char *path
 *   The path of the file.
 * @param struct json_error *error
 *   Receives the reason of a refusal.
 *
 * @return enum json_status
 *   JSON_OK when the file is on the disk. Otherwise why not.
 */
enum json_status __wrap_json_save(const struct json *node, const char *path, struct json_error *error);

/** {@inheritdoc} */
enum json_status __wrap_json_save(const struct json *node, const char *path, struct json_error *error) {
  enum json_status status = __real_json_save(node, path, error);
  if (status != JSON_OK || !is_folder_refused) {
    return status;
  }
  *error = (struct json_error){.status = JSON_NAME_NOT_SYNCED, .system_error = EIO, .reason = "the folder isn't on the disk"};
  return JSON_NAME_NOT_SYNCED;
}

/**
 * Check a folder that can't be written to the disk, for a model and for a pair: the file is there,
 * and the answer is another one than for a file that isn't written.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_refused_folder(void) {
  static const char *const names[] = {"a model in a folder that can't be synced", "a pair in a folder that can't be synced"};
  const struct lstm_model_options model_options = {.input_size = 1, .states_size = 1, .output_size = 1, .output = LSTM_OUTPUT_NUMBER};
  const struct lstm_pair_options pair_options = {.input_size = 1, .states_size = 1, .class_count = 2};
  struct lstm_model *model = sample_create_model(&model_options, 1);
  struct lstm_pair *pair = sample_create_pair(&pair_options, 1);
  size_t failures = 0;
  for (size_t i = 0; i < 2; i++) {
    struct lstm_error error = {.status = LSTM_OK};
    (void)unlink(TEST_PATH); // The file of the model is there for the pair.
    is_folder_refused = true;
    enum lstm_status status = (i == 0) ? lstm_model_save(model, TEST_PATH, &error) : lstm_pair_save(pair, TEST_PATH, &error);
    is_folder_refused = false;
    struct lstm_model *opened_model = NULL;
    struct lstm_pair *opened_pair = NULL;
    enum lstm_status open_status = (i == 0) ? lstm_model_open(TEST_PATH, LSTM_NO_LIMIT, &opened_model, NULL) : lstm_pair_open(TEST_PATH, LSTM_NO_LIMIT, &opened_pair, NULL);
    lstm_model_destroy(&opened_model);
    lstm_pair_destroy(&opened_pair);
    unit_test_begin_case(names[i]);
    failures += sample_check_status("the status", status, LSTM_NAME_NOT_SYNCED);
    failures += sample_check_status("the status of the error", error.status, LSTM_NAME_NOT_SYNCED);
    failures += unit_test_int("the number of the system", error.system_error, EIO);
    failures += unit_test_text("the reason", error.reason, "the folder isn't on the disk");
    failures += sample_check_status("opening the file", open_status, LSTM_OK);
    unit_test_end_case();
  }
  lstm_model_destroy(&model);
  lstm_pair_destroy(&pair);
  return failures;
}

/**
 * A path that can't be opened.
 */
struct wrong_path {

  /**
   * What is wrong.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The path.
   *
   * @var const char *path.
   */
  const char *path;

  /**
   * The largest length that the file may have.
   *
   * @var size_t max_length.
   */
  size_t max_length;

  /**
   * What the library says.
   *
   * @var enum lstm_status status.
   */
  enum lstm_status status;

  /**
   * The number of the system.
   *
   * @var int system_error.
   */
  int system_error;
};

/**
 * Check files that can't be opened, and the limit for their length.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_refused_opens(void) {
  char text[TEXT_SIZE];
  write_small_text(text, MEMBER_COUNT, NULL);
  size_t length = strlen(text);
  const struct wrong_path tests[] = {
    {"opening without a path", NULL, LSTM_NO_LIMIT, LSTM_BAD_ARGUMENT, 0},
    {"opening a file that isn't there", "nowhere.json", LSTM_NO_LIMIT, LSTM_READ_FAILED, ENOENT},
    {"opening a folder", ".", LSTM_NO_LIMIT, LSTM_READ_FAILED, EISDIR},
    {"opening a file with the limit 0", TEST_PATH, 0, LSTM_BAD_ARGUMENT, 0},
    {"opening a file with one byte too many", TEST_PATH, length - 1, LSTM_TOO_LARGE, 0},
  };
  size_t failures = unit_test_write_text(TEST_PATH, text);
  for (size_t i = 0; i < sizeof(tests) / sizeof(tests[0]); i++) {
    double number = 0.0;
    void *other = &number;
    struct lstm_model *model = other;
    struct lstm_error error = {.status = LSTM_OK};
    enum lstm_status status = lstm_model_open(tests[i].path, tests[i].max_length, &model, &error);
    unit_test_begin_case(tests[i].name);
    failures += sample_check_status("the status", status, tests[i].status);
    failures += sample_check_status("the status of the error", error.status, tests[i].status);
    failures += unit_test_int("the number of the system", error.system_error, tests[i].system_error);
    failures += unit_test_report("the error", "it has a reason", error.reason[0] != '\0');
    failures += unit_test_null("the model", model);
    unit_test_end_case();
  }

  // The sentence for a file that isn't there: no place, and the words of the system.
  struct lstm_model *model = NULL;
  struct lstm_error error = {.reason = ""};
  enum lstm_status status = lstm_model_open("nowhere.json", LSTM_NO_LIMIT, &model, &error);
  char sentence[LSTM_ERROR_TEXT_SIZE];
  lstm_error_text(&error, sentence);
  const char *system_words = strerror(ENOENT);
  const char *place = strstr(sentence, system_words);
  failures += sample_check_status("opening a file that isn't there again: the status", status, LSTM_READ_FAILED);
  failures += unit_test_text("opening a file that isn't there again: the sentence", sentence, error.reason);
  failures += unit_test_report("opening a file that isn't there again", "the sentence has the words of the system", place != NULL);
  status = lstm_model_open(TEST_PATH, length, &model, NULL);
  failures += sample_check_status("opening a file that has the largest length: the status", status, LSTM_OK);
  lstm_model_destroy(&model);
  status = lstm_model_open(TEST_PATH, LSTM_NO_LIMIT, NULL, &error);
  failures += sample_check_status("opening without a place: the status", status, LSTM_BAD_ARGUMENT);
  return failures + unit_test_text("opening without a place: the reason", error.reason, "the place for the model is missing");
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
  struct lstm_model *model = NULL;
  struct lstm_error error = {.status = LSTM_OK};
  enum lstm_status status = lstm_model_open(TEST_PATH, LSTM_NO_LIMIT, &model, &error);
  if (status == LSTM_OK) {
    status = lstm_model_save(model, TEST_SECOND_PATH, &error);
  }
  lstm_model_destroy(&model);
  if (status == LSTM_OK) {
    return ALLOCATOR_JOB_DONE;
  }
  return (status == LSTM_NO_MEMORY && error.status == LSTM_NO_MEMORY) ? ALLOCATOR_JOB_FAILED : ALLOCATOR_JOB_WRONG;
}

/**
 * Check that each request for memory that fails is noticed, and that nothing is left then.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_missing_memory(void) {
  char text[TEXT_SIZE];
  write_small_text(text, MEMBER_COUNT, NULL);
  size_t failures = unit_test_write_text(TEST_PATH, text);
  struct allocator_counter *counter = allocator_counter_of_program();
  const struct allocator_counter_job job = {.run = open_and_save, .context = NULL, .request_count = 0, .most_rounds = MOST_ROUNDS};
  struct allocator_counter_result result = allocator_counter_fail_both_ways(counter, &job);
  return failures + unit_test_report("opening and saving a model", result.text, result.is_right);
}

/**
 * Check the reason when the memory for the model itself is missing, and that for the tree which is
 * saved. When libjson has none for a text, the reason is its own.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_memory_reasons(void) {
  char text[TEXT_SIZE];
  write_small_text(text, MEMBER_COUNT, NULL);
  size_t failures = unit_test_write_text(TEST_PATH, text);
  struct allocator_counter *counter = allocator_counter_of_program();
  size_t call_count = allocator_counter_calls(counter);
  struct json *tree = json_open(TEST_PATH, JSON_NO_LIMIT, NULL);
  size_t tree_requests = allocator_counter_calls(counter) - call_count;
  json_destroy(&tree);

  // The requests for the tree come first, and the next one is for the model.
  struct lstm_model *model = NULL;
  struct lstm_error error = {.status = LSTM_OK};
  allocator_counter_fail_once(counter, tree_requests + 1);
  enum lstm_status status = lstm_model_open(TEST_PATH, LSTM_NO_LIMIT, &model, &error);
  allocator_counter_fail_none(counter);
  failures += sample_check_status("opening without memory for the model: the status", status, LSTM_NO_MEMORY);
  failures += unit_test_text("opening without memory for the model: the reason", error.reason, MEMORY_REASON);
  status = lstm_model_open(TEST_PATH, LSTM_NO_LIMIT, &model, NULL);
  failures += sample_check_status("the model to save: the status", status, LSTM_OK);
  error = (struct lstm_error){.status = LSTM_OK};
  allocator_counter_fail_once(counter, 1);
  status = lstm_model_save(model, TEST_SECOND_PATH, &error);
  allocator_counter_fail_none(counter);
  failures += sample_check_status("saving without memory for the tree: the status", status, LSTM_NO_MEMORY);
  failures += unit_test_text("saving without memory for the tree: the reason", error.reason, MEMORY_REASON);
  lstm_model_destroy(&model);
  return failures;
}

/** {@inheritdoc} */
size_t run_model_file_unit_tests(void) {
  size_t failures = check_round_trips();
  failures += check_known_file();
  failures += check_first_version();
  failures += check_extreme_numbers();
  failures += check_cut_files();
  failures += check_members();
  failures += check_wrong_values();
  failures += check_damaged_files();
  failures += check_refused_saves();
  failures += check_full_disk();
  failures += check_refused_folder();
  failures += check_refused_opens();
  failures += check_missing_memory();
  failures += check_memory_reasons();

  // A file that stays is found when main() leaves the folder.
  (void)unlink(TEST_PATH); // It is there after every test before.
  (void)unlink(TEST_SECOND_PATH); // So is this one.
  return failures;
}
