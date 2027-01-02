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
 * @file pair_file_unit_tests.c
 * @brief The tests of a pair in a file: saving, opening, the files of earlier versions, and every
 *   kind of file that is no pair.
 */

#include <errno.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <allocator_counter.h>
#include <allocator_counter_failures.h>
#include <json_file.h>
#include <test.h>
#include <test_damaged_texts.h>
#include <test_files.h>
#include "pair_file_unit_tests.h"
#include "samples.h"

/**
 * The files of these tests, in the folder of its own that each run has.
 */
#define TEST_PATH "pair.json"
#define TEST_SECOND_PATH "pair-saved-again.json"

/**
 * More rounds than any job here has requests for memory.
 */
#define MOST_ROUNDS 5000

/**
 * Room for the text of a small pair.
 */
#define TEXT_SIZE 2048

/**
 * What the library says when there is no memory.
 */
#define MEMORY_REASON "there is not enough memory"

/**
 * How many steps the answer has that the small pair gives.
 */
#define ANSWER_STEPS 3

/**
 * The weights of an encoder with one input and one state, and those of a decoder with one state and
 * two classes, with its output. Every number was written by hand.
 */
#define ENCODER_WEIGHTS "\"w_f\":[[0,0]],\"b_f\":[0],\"w_i\":[[0,0]],\"b_i\":[0],\"w_c\":[[1,0]],\"b_c\":[0],\"w_o\":[[0,0]],\"b_o\":[0]"
#define DECODER_WEIGHTS "\"w_f\":[[0,0,0]],\"b_f\":[0],\"w_i\":[[0,0,0]],\"b_i\":[0],\"w_c\":[[-4,1,0.5]],\"b_c\":[0],\"w_o\":[[0,0,0]],\"b_o\":[0],\"w_y\":[[3],[-3]],\"b_y\":[0,0.125]"

/**
 * The small pair as it is saved today.
 */
static const char small_pair[] = "{\"kind\":\"encoder-decoder\",\"format\":2,\"input_size\":1,\"states_size\":1,\"class_count\":2,\"encoder_learning_rate\":0.5,\"decoder_learning_rate\":0.25,\"gradient_limit\":0,\"encoder\":{" ENCODER_WEIGHTS "},\"decoder\":{" DECODER_WEIGHTS "}}";

/**
 * The two models of the same pair in a file of version 2, where each had its own options, and the
 * encoder an output that nobody read.
 */
#define OLD_ENCODER "{\"format\":1,\"input_size\":1,\"states_size\":1,\"output_size\":1,\"output\":0,\"learning_rate\":0.5,\"gradient_limit\":0," ENCODER_WEIGHTS ",\"w_y\":[[2]],\"b_y\":[0.25]}"
#define OLD_DECODER "{\"format\":1,\"input_size\":2,\"states_size\":1,\"output_size\":2,\"output\":2,\"learning_rate\":0.25,\"gradient_limit\":0," DECODER_WEIGHTS "}"

/**
 * The same pair, as version 2 has saved it.
 */
static const char old_pair[] = "{\"kind\":\"encoder-decoder\",\"format\":1,\"encoder\":" OLD_ENCODER ",\"decoder\":" OLD_DECODER "}";

/**
 * An old encoder with two states, and an old decoder that reads one number.
 */
#define TWO_STATES_ENCODER "{\"format\":1,\"input_size\":1,\"states_size\":2,\"output_size\":1,\"output\":0,\"learning_rate\":0.5,\"gradient_limit\":0,\"w_f\":[[0,0,0],[0,0,0]],\"b_f\":[0,0],\"w_i\":[[0,0,0],[0,0,0]],\"b_i\":[0,0],\"w_c\":[[0,0,0],[0,0,0]],\"b_c\":[0,0],\"w_o\":[[0,0,0],[0,0,0]],\"b_o\":[0,0],\"w_y\":[[0,0]],\"b_y\":[0]}"
#define ONE_INPUT_DECODER "{\"format\":1,\"input_size\":1,\"states_size\":1,\"output_size\":2,\"output\":2,\"learning_rate\":0.25,\"gradient_limit\":0,\"w_f\":[[0,0]],\"b_f\":[0],\"w_i\":[[0,0]],\"b_i\":[0],\"w_c\":[[0,0]],\"b_c\":[0],\"w_o\":[[0,0]],\"b_o\":[0],\"w_y\":[[0],[0]],\"b_y\":[0,0]}"

/**
 * The answer of the small pair to the question 0.5, a row for each step, from the second program.
 * The likeliest classes are 0, 1 and 0.
 */
static const double small_answer[ANSWER_STEPS * 2] = {
  0.5753418397280327, 0.42465816027196734,
  0.20830146868534882, 0.7916985313146512,
  0.5754952125519186, 0.4245047874480814,
};

/**
 * A change that makes the text of the small pair wrong.
 */
struct wrong_text {

  /**
   * What is wrong then.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The part that is replaced. NULL for the whole text.
   *
   * @var const char *before.
   */
  const char *before;

  /**
   * What stands there instead.
   *
   * @var const char *after.
   */
  const char *after;

  /**
   * The reason that a program gets.
   *
   * @var const char *reason.
   */
  const char *reason;
};

/**
 * The reasons that several texts have.
 */
#define KIND_REASON "the file holds no pair"
#define FORMAT_REASON "the pair in the file has a format that this version of the library doesn't know"
#define MATRIX_REASON "w_f: the matrix doesn't fit the sizes in the file"
#define MODELS_REASON "the two models in the file don't fit each other"

/**
 * The changes of today's file, one for each kind of mistake.
 */
static const struct wrong_text wrong_texts[] = {
  {"the file of one model", NULL, OLD_ENCODER, KIND_REASON},
  {"an empty object as a pair", NULL, "{}", KIND_REASON},
  {"a list as a pair", NULL, "[1]", KIND_REASON},
  {"no kind", "\"kind\":\"encoder-decoder\",", "", KIND_REASON},
  {"another kind", "\"encoder-decoder\"", "\"encoder\"", KIND_REASON},
  {"a kind that is a number", "\"encoder-decoder\"", "1", KIND_REASON},
  {"a kind that is null", "\"encoder-decoder\"", "null", KIND_REASON},
  {"a kind that is true", "\"encoder-decoder\"", "true", KIND_REASON},
  {"a kind that is a list", "\"encoder-decoder\"", "[\"encoder-decoder\"]", KIND_REASON},
  {"a kind that is an object", "\"encoder-decoder\"", "{\"a\":1}", KIND_REASON},
  {"no format", "\"format\":2,", "", "the member \"format\" is missing"},
  {"a later format", "\"format\":2", "\"format\":3", FORMAT_REASON},
  {"an earlier format", "\"format\":2", "\"format\":0", "the member \"format\" is below 1"},
  {"the format of version 2", "\"format\":2", "\"format\":1", "the member \"input_size\" is unknown"},
  {"no encoder", "\"encoder\":{", "\"question\":{", "the member \"question\" is unknown"},
  {"no decoder", "\"decoder\":{", "\"answer\":{", "the member \"answer\" is unknown"},
  {"an encoder that is a number", "{" ENCODER_WEIGHTS "}", "1", "the member \"encoder\" isn't an object"},
  {"a decoder that is a list", "{" DECODER_WEIGHTS "}", "[1]", "the member \"decoder\" isn't an object"},
  {"an unknown member", "\"format\":2", "\"format\":2,\"attention\":1", "the member \"attention\" is unknown"},
  {"a name with control characters", "\"format\":2", "\"format\":2,\"at\\ttention\\u007f\":1", "the member \"at tention \" is unknown"},
  {"a member twice", "\"format\":2", "\"format\":2,\"format\":2", "the member \"format\" is there twice"},
  {"no input", "\"input_size\":1", "\"input_size\":0", "the member \"input_size\" is below 1"},
  {"another input", "\"input_size\":1", "\"input_size\":2", "encoder: " MATRIX_REASON},
  {"an input that no file can have", "\"input_size\":1", "\"input_size\":18446744073709551615", "the member \"input_size\" is above 9007199254740991"},
  {"more classes than a file can have", "\"class_count\":2", "\"class_count\":18446744073709551615", "the member \"class_count\" is above 9007199254740991"},
  {"the largest number of classes of a file", "\"class_count\":2", "\"class_count\":9007199254740991", "decoder: " MATRIX_REASON},
  {"no states", "\"states_size\":1", "\"states_size\":0", "the member \"states_size\" is below 1"},
  {"other states", "\"states_size\":1", "\"states_size\":2", "encoder: " MATRIX_REASON},
  {"no classes", "\"class_count\":2", "\"class_count\":0", "the member \"class_count\" is below 1"},
  {"other classes", "\"class_count\":2", "\"class_count\":3", "decoder: " MATRIX_REASON},
  {"an encoder with a negative learning rate", "\"encoder_learning_rate\":0.5", "\"encoder_learning_rate\":-1", "the member \"encoder_learning_rate\" is below 0"},
  {"a decoder with a negative learning rate", "\"decoder_learning_rate\":0.25", "\"decoder_learning_rate\":-1", "the member \"decoder_learning_rate\" is below 0"},
  {"a negative limit", "\"gradient_limit\":0", "\"gradient_limit\":-1", "the member \"gradient_limit\" is below 0"},
  {"an encoder with an output", "\"b_o\":[0]},", "\"b_o\":[0],\"w_y\":[[2]],\"b_y\":[0.25]},", "encoder: the member \"w_y\" is unknown"},
  {"a decoder without its output", ",\"w_y\":[[3],[-3]],\"b_y\":[0,0.125]", "", "decoder: the member \"w_y\" is missing"},
  {"an encoder with a wrong first matrix", "\"w_f\":[[0,0]]", "\"w_f\":[[0]]", "encoder: " MATRIX_REASON},
  {"an encoder with a wrong later matrix", "\"w_c\":[[1,0]]", "\"w_c\":[[1]]", "encoder: w_c: row 1: the number of elements is 1, and 2 is needed"},
  {"an encoder with a wrong number", "\"w_c\":[[1,0]]", "\"w_c\":[[1,null]]", "encoder: w_c: row 1: element 2 is no finite number"},
  {"a decoder with a wrong matrix", "\"w_f\":[[0,0,0]]", "\"w_f\":[[0,0]]", "decoder: " MATRIX_REASON},
  {"a decoder with a wrong later matrix", "\"w_c\":[[-4,1,0.5]]", "\"w_c\":[[-4,1]]", "decoder: w_c: row 1: the number of elements is 2, and 3 is needed"},
  {"a decoder with a wrong output", "\"w_y\":[[3],[-3]]", "\"w_y\":[[3]]", "decoder: w_y: the matrix doesn't fit the sizes in the file"},
  {"a decoder with a wrong bias", "\"b_y\":[0,0.125]", "\"b_y\":[0]", "decoder: b_y: the number of elements is 1, and 2 is needed"},
};

/**
 * The changes of an old file.
 */
static const struct wrong_text wrong_old_texts[] = {
  {"old: the format of today", "\"format\":1,\"encoder\"", "\"format\":2,\"encoder\"", "the member \"input_size\" is missing"},
  {"old: no encoder", "\"encoder\":{", "\"question\":{", "the member \"question\" is unknown"},
  {"old: no decoder", "\"decoder\":{", "\"answer\":{", "the member \"answer\" is unknown"},
  {"old: an encoder that is a number", OLD_ENCODER, "1", "the member \"encoder\" isn't an object"},
  {"old: a decoder that is a list", OLD_DECODER, "[1]", "the member \"decoder\" isn't an object"},
  {"old: an unknown member", "\"format\":1,\"encoder\"", "\"format\":1,\"attention\":1,\"encoder\"", "the member \"attention\" is unknown"},
  {"old: a member twice", "\"format\":1,\"encoder\"", "\"format\":1,\"format\":1,\"encoder\"", "the member \"format\" is there twice"},
  {"old: an encoder of another format", "\"encoder\":{\"format\":1", "\"encoder\":{\"format\":2", "encoder: the model in the file has a format that this version of the library doesn't know"},
  {"old: an encoder without its learning rate", "\"learning_rate\":0.5,", "", "encoder: the member \"learning_rate\" is missing"},
  {"old: a decoder with a wrong matrix", "\"w_f\":[[0,0,0]]", "\"w_f\":[[0,0]]", "decoder: " MATRIX_REASON},
  {"old: a decoder with a wrong bias", "\"b_y\":[0,0.125]", "\"b_y\":[0]", "decoder: b_y: the number of elements is 1, and 2 is needed"},
  {"old: an encoder with a negative learning rate", "\"learning_rate\":0.5", "\"learning_rate\":-1", "encoder: the member \"learning_rate\" is below 0"},
  {"old: two models with different states", OLD_ENCODER, TWO_STATES_ENCODER, MODELS_REASON},
  {"old: two models with different limits", "\"learning_rate\":0.25,\"gradient_limit\":0", "\"learning_rate\":0.25,\"gradient_limit\":1", MODELS_REASON},
  {"old: a decoder without classes", "\"output\":2", "\"output\":0", MODELS_REASON},
  {"old: a decoder that can't read its classes", OLD_DECODER, ONE_INPUT_DECODER, MODELS_REASON},
};

/**
 * Write a text into a file, and open it as a pair.
 *
 * @param const char *text
 *   The text.
 * @param struct lstm_error *error
 *   Receives the reason of a refusal. It may be NULL.
 *
 * @return struct lstm_pair*
 *   The pair, or NULL.
 */
static struct lstm_pair* open_text(const char *text, struct lstm_error *error) {
  struct lstm_pair *pair = NULL;
  if (unit_test_write_text(TEST_PATH, text) != 0) {
    return NULL;
  }
  enum lstm_status status = lstm_pair_open(TEST_PATH, LSTM_NO_LIMIT, &pair, error);
  return (status == LSTM_OK) ? pair : NULL;
}

/**
 * Check the two files that were written by hand, today's and an old one: the answer is the one of
 * the second program, and both are saved as today's text.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_known_files(void) {
  static const char *const names[] = {"a pair written by hand", "the same pair in a file of version 2"};
  const char *const texts[] = {small_pair, old_pair};
  double number = 0.5;
  const struct matrix question = {.items = &number, .row_count = 1, .column_count = 1};
  size_t failures = 0;
  for (size_t i = 0; i < 2; i++) {
    struct lstm_error error = {.reason = ""};
    struct lstm_pair *pair = open_text(texts[i], &error);
    const struct lstm_pair_options options = lstm_pair_options(pair);
    struct matrix *answer = NULL;
    enum lstm_status status = lstm_pair_predict(pair, ANSWER_STEPS, &question, &answer);
    enum lstm_status save_status = lstm_pair_save(pair, TEST_SECOND_PATH, NULL);
    unit_test_begin_case(names[i]);
    failures += unit_test_text("the reason of a refusal", error.reason, "");
    failures += unit_test_report("its sizes", "they are those of the file", options.input_size == 1 && options.states_size == 1 && options.class_count == 2);
    failures += unit_test_value("the learning rate of the encoder", options.learning_rates.encoder, 0.5);
    failures += unit_test_value("the learning rate of the decoder", options.learning_rates.decoder, 0.25);
    failures += unit_test_value("its limit of 0 is none", options.gradient_limit, PARAMETER_NO_LIMIT);
    failures += sample_check_status("the status of an answer", status, LSTM_OK);
    failures += unit_test_report("the answer", "it is there", answer != NULL);
    if (answer != NULL) {
      struct unit_test_tolerance tolerance = unit_test_within(1e-15);
      failures += unit_test_close_array("the answer", tolerance, answer->items, small_answer, sizeof(small_answer) / sizeof(small_answer[0]));
    }
    failures += sample_check_status("the status of saving it", save_status, LSTM_OK);
    failures += unit_test_file_text("the saved text", TEST_SECOND_PATH, small_pair);
    unit_test_end_case();
    matrix_destroy(&answer);
    lstm_pair_destroy(&pair);
  }
  return failures;
}

/**
 * Check that a trained pair comes back from its file as it was, and learns the same afterwards.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_round_trip(void) {
  double steps[] = {0.3, -0.2, 0.9, 0.1, -0.7, 0.6};
  double answers[] = {0.0, 1.0, 0.0, 1.0, 0.0, 0.0};
  const struct matrix input = {.items = steps, .row_count = 3, .column_count = 2};
  const struct matrix expected = {.items = answers, .row_count = 2, .column_count = 3};
  const struct lstm_example example = {.input = &input, .expected = &expected};
  const struct lstm_pair_options options = {.input_size = 2, .states_size = 4, .class_count = 3, .learning_rates = {.encoder = 0.4, .decoder = 0.5}, .gradient_limit = 0.7};
  struct lstm_pair *pair = sample_create_pair(&options, 91);

  // A few trainings give the weights all their digits. The file has the rates of now, and not
  // those from the beginning.
  enum lstm_status status = LSTM_OK;
  for (size_t update = 0; update < 5 && status == LSTM_OK; update++) {
    status = lstm_pair_train(pair, &example, 1, NULL);
  }
  const struct lstm_pair_rates rates = {.encoder = 0.1, .decoder = 0.3};
  enum lstm_status rates_status = lstm_pair_set_learning_rates(pair, &rates);
  enum lstm_status save_status = lstm_pair_save(pair, TEST_PATH, NULL);
  struct lstm_pair *opened = NULL;
  enum lstm_status open_status = lstm_pair_open(TEST_PATH, LSTM_NO_LIMIT, &opened, NULL);
  size_t failures = unit_test_report("a trained pair", "it learns", status == LSTM_OK && rates_status == LSTM_OK);
  failures += unit_test_report("a trained pair", "it is saved and opened", save_status == LSTM_OK && open_status == LSTM_OK);
  if (opened == NULL) {
    lstm_pair_destroy(&pair);
    return failures + 1;
  }
  const struct lstm_pair_options opened_options = lstm_pair_options(opened);
  struct sample_numbers weights = sample_pair_weights(pair);
  struct sample_numbers opened_weights = sample_pair_weights(opened);
  failures += unit_test_report("a trained pair", "its sizes come back", opened_options.input_size == 2 && opened_options.states_size == 4 && opened_options.class_count == 3);
  failures += unit_test_value("a trained pair: the learning rate of the encoder", opened_options.learning_rates.encoder, 0.1);
  failures += unit_test_value("a trained pair: the learning rate of the decoder", opened_options.learning_rates.decoder, 0.3);
  failures += unit_test_value("a trained pair: the limit", opened_options.gradient_limit, 0.7);
  failures += unit_test_size("a trained pair: the number of weights", opened_weights.count, weights.count);
  failures += unit_test_identical("a trained pair: the weights", opened_weights.items, weights.items, weights.count);
  double loss = 0.0;
  double opened_loss = 1.0;
  status = lstm_pair_train(pair, &example, 1, &loss);
  open_status = lstm_pair_train(opened, &example, 1, &opened_loss);
  weights = sample_pair_weights(pair);
  opened_weights = sample_pair_weights(opened);
  failures += unit_test_report("a trained pair", "both learn once more", status == LSTM_OK && open_status == LSTM_OK);
  failures += unit_test_value("a trained pair: the loss of one more update", opened_loss, loss);
  failures += unit_test_identical("a trained pair: the weights after one more update", opened_weights.items, weights.items, weights.count);
  lstm_pair_destroy(&opened);
  lstm_pair_destroy(&pair);
  return failures;
}

/**
 * Check that texts that aren't a pair are refused with their reason.
 *
 * @param const char *right_text
 *   The text that is changed.
 * @param const struct wrong_text *changes
 *   The changes.
 * @param size_t count
 *   How many there are.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_wrong_texts(const char *right_text, const struct wrong_text *changes, size_t count) {
  size_t failures = 0;
  for (size_t i = 0; i < count; i++) {
    // What stands before the part, the new part, and what stands behind it.
    const struct wrong_text *wrong = &changes[i];
    const char *place = (wrong->before == NULL) ? right_text : strstr(right_text, wrong->before);
    size_t length = (wrong->before == NULL) ? strlen(right_text) : strlen(wrong->before);
    sample_begin_case("the file of a pair", wrong->name);
    failures += unit_test_report("the text", "it has the part that changes", place != NULL);
    if (place != NULL) {
      char text[TEXT_SIZE];
      (void)snprintf(text, sizeof(text), "%.*s%s%s", (int)(place - right_text), right_text, wrong->after, &place[length]); // Every text is shorter.
      double number = 0.0;
      void *other = &number;
      struct lstm_pair *pair = other;
      struct lstm_error error = {.status = LSTM_OK};
      failures += unit_test_write_text(TEST_PATH, text);
      enum lstm_status status = lstm_pair_open(TEST_PATH, LSTM_NO_LIMIT, &pair, &error);
      failures += sample_check_status("the status", status, LSTM_WRONG_FORM);
      failures += sample_check_status("the status of the error", error.status, LSTM_WRONG_FORM);
      failures += unit_test_null("the pair", pair);
      failures += unit_test_text("the reason", error.reason, wrong->reason);
    }
    unit_test_end_case();
  }
  return failures;
}

/**
 * Check that a pair isn't opened as one model.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_pairs_as_models(void) {
  static const char *const names[] = {"a pair opened as one model", "a pair of version 2 opened as one model"};
  const char *const texts[] = {small_pair, old_pair};
  size_t failures = 0;
  for (size_t i = 0; i < 2; i++) {
    struct lstm_model *model = NULL;
    struct lstm_error error = {.reason = ""};
    failures += unit_test_write_text(TEST_PATH, texts[i]);
    enum lstm_status status = lstm_model_open(TEST_PATH, LSTM_NO_LIMIT, &model, &error);
    unit_test_begin_case(names[i]);
    failures += sample_check_status("the status", status, LSTM_WRONG_FORM);
    failures += unit_test_null("the model", model);
    failures += unit_test_text("the reason", error.reason, "the file holds a pair, which lstm_pair_open() opens, and not one model");
    unit_test_end_case();
  }
  return failures;
}

/**
 * Check that a file is refused when it is cut, at whatever place.
 *
 * @param const char *name
 *   The name of the check.
 * @param const char *right_text
 *   The text that is cut.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_cut_file(const char *name, const char *right_text) {
  char text[TEXT_SIZE];
  size_t length = strlen(right_text);
  size_t right_count = 0;
  (void)snprintf(text, sizeof(text), "%s", right_text); // Both texts are shorter.
  for (size_t cut = length; cut > 0; cut--) {
    text[cut - 1] = '\0';
    struct lstm_error error = {.status = LSTM_OK};
    struct lstm_pair *pair = open_text(text, &error);
    bool has_place = (error.line == 1 && error.column > 0);
    right_count += (pair == NULL && error.status == LSTM_WRONG_FORM && has_place) ? 1 : 0;
    lstm_pair_destroy(&pair);
  }
  return unit_test_size(name, right_count, length);
}

/**
 * Open a damaged text for unit_test_damaged_texts(): it is refused, or it is a pair that works.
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
  struct lstm_pair *pair = NULL;
  struct lstm_error error = {.reason = ""};
  enum lstm_status status = lstm_pair_open(TEST_PATH, LSTM_NO_LIMIT, &pair, &error);
  if (status != LSTM_OK) {
    *silent_count += (error.reason[0] == '\0' || error.status != status) ? 1 : 0;
    return status == LSTM_WRONG_FORM && pair == NULL;
  }

  // A changed digit can give another pair. It has to be one that answers.
  double zeros[16] = {0.0};
  const struct lstm_pair_options options = lstm_pair_options(pair);
  const struct matrix question = {.items = zeros, .row_count = 1, .column_count = options.input_size};
  struct matrix *answer = NULL;
  status = lstm_pair_predict(pair, 2, &question, &answer);
  matrix_destroy(&answer);
  lstm_pair_destroy(&pair);
  return options.input_size <= 16 && status == LSTM_OK;
}

/**
 * Check what can't be saved or opened, and that an earlier file stays as it was.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_refused_files(void) {
  struct lstm_pair *pair = open_text(small_pair, NULL);
  struct lstm_error error = {.reason = ""};
  enum lstm_status status = lstm_pair_save(NULL, TEST_PATH, &error);
  size_t failures = sample_check_status("saving without a pair: the status", status, LSTM_BAD_ARGUMENT);
  failures += unit_test_text("saving without a pair: the reason", error.reason, "the pair or the path is NULL");
  status = lstm_pair_save(pair, NULL, &error);
  failures += sample_check_status("saving a pair without a path: the status", status, LSTM_BAD_ARGUMENT);
  failures += unit_test_text("saving a pair without a path: the reason", error.reason, "the pair or the path is NULL");
  status = lstm_pair_save(pair, "nowhere/pair.json", &error);
  failures += sample_check_status("saving a pair in a folder that isn't there: the status", status, LSTM_WRITE_FAILED);
  failures += unit_test_int("saving a pair in a folder that isn't there: the number of the system", error.system_error, ENOENT);

  // A number that JSON can't write, in either half.
  static const char *const names[] = {"saving a pair whose encoder has a weight that isn't a number", "saving a pair whose decoder has one", "saving a pair whose output has one"};
  static const char *const blocks[] = {"encoder, candidate, bias", "decoder, forget gate, weight", "output, bias"};
  for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
    const struct parameter_block block = sample_pair_block(pair, blocks[i]);
    double kept = block.values[0];
    block.values[0] = (double)NAN;
    status = lstm_pair_save(pair, TEST_PATH, &error);
    block.values[0] = kept;
    unit_test_begin_case(names[i]);
    failures += sample_check_status("the status", status, LSTM_RESULT_NOT_FINITE);
    failures += unit_test_file_text("the earlier file", TEST_PATH, small_pair);
    unit_test_end_case();
  }

  // Files that can't be opened.
  struct lstm_pair *other = pair;
  status = lstm_pair_open(NULL, LSTM_NO_LIMIT, &other, &error);
  failures += sample_check_status("opening a pair without a path: the status", status, LSTM_BAD_ARGUMENT);
  failures += unit_test_null("opening a pair without a path", other);
  other = pair;
  status = lstm_pair_open("nowhere.json", LSTM_NO_LIMIT, &other, &error);
  failures += sample_check_status("opening a pair that isn't there: the status", status, LSTM_READ_FAILED);
  failures += unit_test_int("opening a pair that isn't there: the number of the system", error.system_error, ENOENT);
  failures += unit_test_null("opening a pair that isn't there", other);
  size_t length = strlen(small_pair);
  status = lstm_pair_open(TEST_PATH, length - 1, &other, &error);
  failures += sample_check_status("opening a pair with one byte too many: the status", status, LSTM_TOO_LARGE);
  status = lstm_pair_open(TEST_PATH, 0, &other, &error);
  failures += sample_check_status("opening a pair with the limit 0: the status", status, LSTM_BAD_ARGUMENT);
  status = lstm_pair_open(TEST_PATH, length, &other, NULL);
  failures += sample_check_status("opening a pair that has the largest length: the status", status, LSTM_OK);
  lstm_pair_destroy(&other);
  status = lstm_pair_open(TEST_PATH, LSTM_NO_LIMIT, NULL, &error);
  failures += sample_check_status("opening a pair without a place: the status", status, LSTM_BAD_ARGUMENT);
  failures += unit_test_text("opening a pair without a place: the reason", error.reason, "the place for the pair is missing");
  lstm_pair_destroy(&pair);
  return failures;
}

/**
 * Open the small pair, and save it again.
 *
 * @param void *context
 *   Not read.
 *
 * @return enum allocator_job_result
 *   How it ended.
 */
static enum allocator_job_result open_and_save(void *context) {
  (void)context;
  struct lstm_pair *pair = NULL;
  struct lstm_error error = {.status = LSTM_OK};
  enum lstm_status status = lstm_pair_open(TEST_PATH, LSTM_NO_LIMIT, &pair, &error);
  if (status == LSTM_OK) {
    status = lstm_pair_save(pair, TEST_SECOND_PATH, &error);
  }
  lstm_pair_destroy(&pair);
  if (status == LSTM_OK) {
    return ALLOCATOR_JOB_DONE;
  }
  return (status == LSTM_NO_MEMORY && error.status == LSTM_NO_MEMORY) ? ALLOCATOR_JOB_FAILED : ALLOCATOR_JOB_WRONG;
}

/**
 * Check that each request for memory that fails is noticed, and that nothing is left then.
 *
 * @param const char *name
 *   The name of the check.
 * @param const char *text
 *   The file.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_missing_memory(const char *name, const char *text) {
  size_t failures = unit_test_write_text(TEST_PATH, text);
  struct allocator_counter *counter = allocator_counter_of_program();
  const struct allocator_counter_job job = {.run = open_and_save, .context = NULL, .request_count = 0, .most_rounds = MOST_ROUNDS};
  struct allocator_counter_result result = allocator_counter_fail_both_ways(counter, &job);
  return failures + unit_test_report(name, result.text, result.is_right);
}

/**
 * Check the reason when the memory for a part of the pair itself is missing. When libjson has none
 * for a text, the reason is its own.
 *
 * @param const char *name
 *   The name of the check.
 * @param const char *text
 *   The file.
 * @param size_t request_number
 *   Which request for memory fails, counted from the first one.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_memory_reason(const char *name, const char *text, size_t request_number) {
  size_t failures = unit_test_write_text(TEST_PATH, text);
  struct allocator_counter *counter = allocator_counter_of_program();
  struct lstm_pair *pair = NULL;
  struct lstm_error error = {.status = LSTM_OK};
  allocator_counter_fail_once(counter, request_number);
  enum lstm_status status = lstm_pair_open(TEST_PATH, LSTM_NO_LIMIT, &pair, &error);
  allocator_counter_fail_none(counter);
  unit_test_begin_case(name);
  failures += sample_check_status("the status", status, LSTM_NO_MEMORY);
  failures += unit_test_text("the reason", error.reason, MEMORY_REASON);
  failures += unit_test_null("the pair", pair);
  unit_test_end_case();
  return failures;
}

/**
 * Count the requests for memory of a call that opens a file.
 *
 * @param const char *text
 *   The file.
 * @param bool is_tree_only
 *   Whether only the tree of its text is made, and no pair.
 *
 * @return size_t
 *   How many there are.
 */
static size_t count_requests(const char *text, bool is_tree_only) {
  size_t failures = unit_test_write_text(TEST_PATH, text);
  const struct allocator_counter *counter = allocator_counter_of_program();
  size_t call_count = allocator_counter_calls(counter);
  struct json *tree = NULL;
  struct lstm_pair *pair = NULL;
  if (is_tree_only) {
    tree = json_open(TEST_PATH, JSON_NO_LIMIT, NULL);
  } else {
    enum lstm_status status = lstm_pair_open(TEST_PATH, LSTM_NO_LIMIT, &pair, NULL);
    failures += (status == LSTM_OK) ? 0 : 1;
  }
  size_t request_count = allocator_counter_calls(counter) - call_count;
  json_destroy(&tree);
  lstm_pair_destroy(&pair);
  return (failures == 0) ? request_count : 0;
}

/**
 * Check the reasons for both formats of a pair. The requests for the tree come first, and the next
 * one is for the pair. An old file has two models, and the pair that takes them comes last.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_memory_reasons(void) {
  size_t tree_requests = count_requests(small_pair, true);
  size_t old_requests = count_requests(old_pair, false);
  size_t failures = check_memory_reason("opening without memory for the pair", small_pair, tree_requests + 1);
  return failures + check_memory_reason("opening a pair of version 2 without memory for the last array", old_pair, old_requests);
}

/** {@inheritdoc} */
size_t run_pair_file_unit_tests(void) {
  size_t silent_count = 0;
  size_t failures = check_known_files();
  failures += check_round_trip();
  failures += check_wrong_texts(small_pair, wrong_texts, sizeof(wrong_texts) / sizeof(wrong_texts[0]));
  failures += check_wrong_texts(old_pair, wrong_old_texts, sizeof(wrong_old_texts) / sizeof(wrong_old_texts[0]));
  failures += check_pairs_as_models();
  failures += check_cut_file("a pair that is cut at each place in turn: the refusals with a place", small_pair);
  failures += check_cut_file("a pair of version 2 that is cut at each place: the refusals with a place", old_pair);
  failures += unit_test_damaged_texts("the file of a pair", small_pair, sizeof(small_pair) - 1, open_damaged_text, &silent_count);
  failures += unit_test_damaged_texts("the file of a pair of version 2", old_pair, sizeof(old_pair) - 1, open_damaged_text, &silent_count);
  failures += unit_test_size("the damaged files of a pair that are refused without a reason", silent_count, 0);
  failures += check_refused_files();
  failures += check_missing_memory("opening and saving a pair", small_pair);
  failures += check_missing_memory("opening and saving a pair of version 2", old_pair);
  failures += check_memory_reasons();

  // A file that stays is found when main() leaves the folder.
  (void)remove(TEST_PATH); // It is there after every test before.
  (void)remove(TEST_SECOND_PATH); // So is this one.
  return failures;
}
