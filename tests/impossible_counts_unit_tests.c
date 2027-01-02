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
 * @file impossible_counts_unit_tests.c
 * @brief The tests of counts that no array can have, such as one that went below 0. A function that
 *   believes such a count reads behind its array.
 */

#include <stddef.h>
#include <stdint.h>
#include <allocator_counter.h>
#include <allocator_counter_failures.h>
#include <prng.h>
#include <test.h>
#include "../include/lstm_classes.h"
#include "../include/lstm_model.h"
#include "../include/lstm_pair.h"
#include "impossible_counts_unit_tests.h"
#include "samples.h"

/**
 * The most items that an array can have: examples, classes, and the numbers of a matrix.
 */
#define MOST_EXAMPLES ((size_t)PTRDIFF_MAX / sizeof(struct lstm_example))
#define MOST_STEPS ((size_t)PTRDIFF_MAX / sizeof(size_t))
#define MOST_NUMBERS ((size_t)PTRDIFF_MAX / sizeof(double))

/**
 * How many steps the array of classes has.
 */
#define STEP_COUNT 3

/**
 * What the place for a loss holds before a call.
 */
#define UNTOUCHED_LOSS 7.0

/**
 * What gets the examples.
 */
struct trained {

  /**
   * A model of two classes.
   *
   * @var struct lstm_model *model.
   */
  struct lstm_model *model;

  /**
   * A pair of two classes.
   *
   * @var struct lstm_pair *pair.
   */
  struct lstm_pair *pair;
};

/**
 * A call with some examples.
 *
 * @param struct trained *trained
 *   The model and the pair.
 * @param const struct lstm_example *examples
 *   The examples.
 * @param size_t example_count
 *   How many there are.
 *
 * @return enum lstm_status
 *   Its answer, or LSTM_OK when it refuses the call and changes the place for the result.
 */
typedef enum lstm_status (*example_function)(struct trained *trained, const struct lstm_example *examples, size_t example_count);

/**
 * A function that gets examples.
 */
struct example_call {

  /**
   * Its name.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The call.
   *
   * @var example_function call.
   */
  example_function call;
};

/**
 * Train a model.
 *
 * @param struct trained *trained
 *   The model and the pair.
 * @param const struct lstm_example *examples
 *   The examples.
 * @param size_t example_count
 *   How many there are.
 *
 * @return enum lstm_status
 *   Its answer, or LSTM_OK when it refuses the call and changes the place for the result.
 */
static enum lstm_status train_model(struct trained *trained, const struct lstm_example *examples, size_t example_count) {
  double loss = UNTOUCHED_LOSS;
  enum lstm_status status = lstm_model_train(trained->model, examples, example_count, &loss);
  return (loss == UNTOUCHED_LOSS) ? status : LSTM_OK;
}

/**
 * Measure a model.
 *
 * @param struct trained *trained
 *   The model and the pair.
 * @param const struct lstm_example *examples
 *   The examples.
 * @param size_t example_count
 *   How many there are.
 *
 * @return enum lstm_status
 *   Its answer, or LSTM_OK when it refuses the call and changes the place for the result.
 */
static enum lstm_status measure_model(struct trained *trained, const struct lstm_example *examples, size_t example_count) {
  struct lstm_measure measure = {.loss = UNTOUCHED_LOSS};
  enum lstm_status status = lstm_model_measure(trained->model, examples, example_count, &measure);
  return (measure.loss == UNTOUCHED_LOSS) ? status : LSTM_OK;
}

/**
 * Train a pair.
 *
 * @param struct trained *trained
 *   The model and the pair.
 * @param const struct lstm_example *examples
 *   The examples.
 * @param size_t example_count
 *   How many there are.
 *
 * @return enum lstm_status
 *   Its answer, or LSTM_OK when it refuses the call and changes the place for the result.
 */
static enum lstm_status train_pair(struct trained *trained, const struct lstm_example *examples, size_t example_count) {
  double loss = UNTOUCHED_LOSS;
  enum lstm_status status = lstm_pair_train(trained->pair, examples, example_count, &loss);
  return (loss == UNTOUCHED_LOSS) ? status : LSTM_OK;
}

/**
 * Measure a pair.
 *
 * @param struct trained *trained
 *   The model and the pair.
 * @param const struct lstm_example *examples
 *   The examples.
 * @param size_t example_count
 *   How many there are.
 *
 * @return enum lstm_status
 *   Its answer, or LSTM_OK when it refuses the call and changes the place for the result.
 */
static enum lstm_status measure_pair(struct trained *trained, const struct lstm_example *examples, size_t example_count) {
  struct lstm_measure measure = {.loss = UNTOUCHED_LOSS};
  enum lstm_status status = lstm_pair_measure(trained->pair, examples, example_count, &measure);
  return (measure.loss == UNTOUCHED_LOSS) ? status : LSTM_OK;
}

/**
 * Every function that gets examples.
 */
static const struct example_call example_calls[] = {
  {"lstm_model_train()", train_model},
  {"lstm_model_measure()", measure_model},
  {"lstm_pair_train()", train_pair},
  {"lstm_pair_measure()", measure_pair},
};

/**
 * Check numbers of examples, behind one that is right.
 *
 * @param struct trained *trained
 *   The model and the pair.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_example_counts(struct trained *trained) {
  double numbers[] = {1.0, 0.0};
  const struct matrix row = {.items = numbers, .row_count = 1, .column_count = 2};
  const struct lstm_example examples[] = {{.input = &row, .expected = &row}, {.input = NULL}};
  const struct lstm_example nothing = {.input = NULL};
  size_t failures = 0;
  for (size_t i = 0; i < sizeof(example_calls) / sizeof(example_calls[0]); i++) {
    const struct example_call *test = &example_calls[i];
    unit_test_begin_case(test->name);
    enum lstm_status status = test->call(trained, examples, (size_t)(3 - 4));
    failures += sample_check_status("a number of examples that went below 0", status, LSTM_TOO_LARGE);
    status = test->call(trained, examples, MOST_EXAMPLES + 1);
    failures += sample_check_status("one example more than an array can have", status, LSTM_TOO_LARGE);

    // The first one is refused, so nobody looks at the second one.
    status = test->call(trained, &nothing, MOST_EXAMPLES);
    failures += sample_check_status("the most examples that an array can have", status, LSTM_BAD_ARGUMENT);
    unit_test_end_case();
  }
  return failures;
}

/**
 * Check numbers of steps and of classes.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_class_counts(void) {
  static const size_t classes[STEP_COUNT] = {1, 0, 2};
  struct matrix *matrix = NULL;
  unit_test_begin_case("lstm_classes_to_matrix()");
  enum lstm_status status = lstm_classes_to_matrix(STEP_COUNT, classes, (size_t)(3 - 4), &matrix);
  size_t failures = sample_check_status("a number of steps that went below 0", status, LSTM_TOO_LARGE);
  status = lstm_classes_to_matrix(0, classes, (size_t)(3 - 4), &matrix);
  failures += sample_check_status("the same without a class", status, LSTM_BAD_ARGUMENT);
  status = lstm_classes_to_matrix(1, classes, MOST_STEPS + 1, &matrix);
  failures += sample_check_status("one step more than an array can have", status, LSTM_TOO_LARGE);
  status = lstm_classes_to_matrix(1, classes, MOST_STEPS, &matrix);
  failures += sample_check_status("the most steps that an array can have, with a wrong first class", status, LSTM_BAD_ARGUMENT);
  status = lstm_classes_to_matrix((size_t)(3 - 4), classes, STEP_COUNT, &matrix);
  failures += sample_check_status("a number of classes that went below 0", status, LSTM_TOO_LARGE);
  status = lstm_classes_to_matrix((MOST_NUMBERS / STEP_COUNT) + 1, classes, STEP_COUNT, &matrix);
  failures += sample_check_status("one class more than a matrix can have", status, LSTM_TOO_LARGE);

  // Nobody has the memory for the largest matrix, so its first request fails on purpose.
  struct allocator_counter *counter = allocator_counter_of_program();
  allocator_counter_fail_once(counter, 1);
  status = lstm_classes_to_matrix(MOST_NUMBERS / STEP_COUNT, classes, STEP_COUNT, &matrix);
  allocator_counter_fail_none(counter);
  failures += sample_check_status("the most classes that a matrix can have", status, LSTM_NO_MEMORY);
  failures += unit_test_null("the matrix", matrix);
  unit_test_end_case();
  return failures;
}

/** {@inheritdoc} */
size_t run_impossible_counts_unit_tests(void) {
  struct prng prng = prng_start(5);
  const struct lstm_model_options model_options = {.input_size = 2, .states_size = 1, .output_size = 2, .output = LSTM_OUTPUT_CLASS, .learning_rate = 0.5, .gradient_limit = 1.0};
  const struct lstm_pair_options pair_options = {.input_size = 2, .states_size = 1, .class_count = 2, .learning_rates = {.encoder = 0.5, .decoder = 0.5}, .gradient_limit = 1.0};
  struct trained trained = {.model = NULL};
  enum lstm_status model_status = lstm_model_create(&model_options, prng_uniform, &prng, &trained.model);
  enum lstm_status pair_status = lstm_pair_create(&pair_options, prng_uniform, &prng, &trained.pair);
  size_t failures = sample_check_status("the model for the counts", model_status, LSTM_OK);
  failures += sample_check_status("the pair for the counts", pair_status, LSTM_OK);
  failures += check_example_counts(&trained);
  failures += check_class_counts();
  lstm_model_destroy(&trained.model);
  lstm_pair_destroy(&trained.pair);
  return failures;
}
