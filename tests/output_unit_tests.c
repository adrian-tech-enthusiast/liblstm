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
 * @file output_unit_tests.c
 * @brief The tests of the three kinds of output: what a program sees, the loss with its gradient,
 *   and the share of right answers.
 */

#include <math.h>
#include <num.h>
#include <test.h>
#include "output_unit_tests.h"
#include "samples.h"

/**
 * How far a result may be from the right one. A loss of 1000 has an absolute error of 1e-13, and
 * one of 0 has none.
 */
#define TOLERANCE 1e-12

/**
 * The most outputs of a case.
 */
#define MOST_OUTPUTS 3

/**
 * A raw output with everything that has to come out of it.
 */
struct loss_case {

  /**
   * What the case shows, with the formula of its loss.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The kind of output.
   *
   * @var enum lstm_output output.
   */
  enum lstm_output output;

  /**
   * How many outputs there are.
   *
   * @var size_t count.
   */
  size_t count;

  /**
   * The raw output, from before the sigmoid or the softmax.
   *
   * @var double raw[MOST_OUTPUTS].
   */
  double raw[MOST_OUTPUTS];

  /**
   * What is expected.
   *
   * @var double expected[MOST_OUTPUTS].
   */
  double expected[MOST_OUTPUTS];

  /**
   * The output that a program sees.
   *
   * @var double shown[MOST_OUTPUTS].
   */
  double shown[MOST_OUTPUTS];

  /**
   * The gradient of the loss by the raw output, which is that by the bias of the output.
   *
   * @var double d_raw[MOST_OUTPUTS].
   */
  double d_raw[MOST_OUTPUTS];

  /**
   * The loss.
   *
   * @var double loss.
   */
  double loss;

  /**
   * The share of right answers.
   *
   * @var double right_share.
   */
  double right_share;
};

/**
 * The cases. The sigmoid of log(3) is 3/4, and the softmax of 0, log(2) and log(5) is 1/8, 2/8 and
 * 5/8.
 *
 * The gradient tells a raw output from an expected one that stands in its place: it changes its
 * sign.
 */
static const struct loss_case loss_cases[] = {
  {"numbers: (0.5^2 + 1^2) / 2", LSTM_OUTPUT_NUMBER, 2, {1.5, -1.0}, {1.0, 0.0}, {1.5, -1.0}, {0.5, -1.0}, 0.625, NAN},
  {"numbers: one of two is nearly the expected one", LSTM_OUTPUT_NUMBER, 2, {1.0, 1.0009765625}, {2.0, 1.0}, {1.0, 1.0009765625}, {-1.0, 0.0009765625}, 0.500000476837158203125, NAN},
  {"numbers: 0.001 away", LSTM_OUTPUT_NUMBER, 1, {0.001}, {0.0}, {0.001}, {0.002}, 0.000001, NAN},
  {"numbers: a little more than 0.001 away", LSTM_OUTPUT_NUMBER, 1, {1.001953125}, {1.0}, {1.001953125}, {0.00390625}, 0.000003814697265625, NAN},
  {"yes or no: -(log(3/4) + log(3/4)) / 2", LSTM_OUTPUT_YES_NO, 2, {1.0986122886681098, 1.0986122886681098}, {1.0, 1.0}, {0.75, 0.75}, {-0.125, -0.125}, 0.28768207245178092744, 1.0},
  {"yes or no: -(log(3/4) + log(1/4)) / 2, and one is wrong", LSTM_OUTPUT_YES_NO, 2, {1.0986122886681098, 1.0986122886681098}, {1.0, 0.0}, {0.75, 0.75}, {-0.125, 0.375}, 0.83698821678583577, 0.5},
  {"yes or no: -log(sigmoid(0.2)), a yes that isn't sure", LSTM_OUTPUT_YES_NO, 1, {0.2}, {1.0}, {0.549833997312478}, {-0.45016600268752209}, 0.5981388693815918347, 1.0},
  {"yes or no: log(2), and 0.5 counts as a yes", LSTM_OUTPUT_YES_NO, 1, {0.0}, {1.0}, {0.5}, {-0.5}, 0.69314718055994530942, 1.0},
  {"yes or no: -log(1 - sigmoid(-0.2)), a no that isn't sure", LSTM_OUTPUT_YES_NO, 1, {-0.2}, {0.0}, {0.450166002687522}, {0.45016600268752209}, 0.5981388693815918347, 1.0},
  {"yes or no: an expected 0.375 counts as a no", LSTM_OUTPUT_YES_NO, 1, {1.0986122886681098}, {0.375}, {0.75}, {0.375}, 0.97431475286934949, 0.0},
  {"yes or no: an expected 0.5 counts as a yes too", LSTM_OUTPUT_YES_NO, 1, {1.0986122886681098}, {0.5}, {0.75}, {0.25}, 0.83698821678583577, 1.0},
  {"yes or no: a very sure and right yes", LSTM_OUTPUT_YES_NO, 1, {1000.0}, {1.0}, {1.0}, {0.0}, 0.0, 1.0},
  {"yes or no: a very sure and wrong yes", LSTM_OUTPUT_YES_NO, 1, {1000.0}, {0.0}, {1.0}, {1.0}, 1000.0, 0.0},
  {"yes or no: a very sure and right no", LSTM_OUTPUT_YES_NO, 1, {-1000.0}, {0.0}, {0.0}, {0.0}, 0.0, 1.0},
  {"yes or no: a very sure and wrong no", LSTM_OUTPUT_YES_NO, 1, {-1000.0}, {1.0}, {0.0}, {-1.0}, 1000.0, 0.0},
  {"classes: -log(5/8)", LSTM_OUTPUT_CLASS, 3, {0.0, 0.69314718055994530942, 1.6094379124341003746}, {0.0, 0.0, 1.0}, {0.125, 0.25, 0.625}, {0.125, 0.25, -0.375}, 0.47000362924573555365, 1.0},
  {"classes: -log(1/8), and the likeliest class is wrong", LSTM_OUTPUT_CLASS, 3, {0.0, 0.69314718055994530942, 1.6094379124341003746}, {1.0, 0.0, 0.0}, {0.125, 0.25, 0.625}, {-0.875, 0.25, 0.625}, 2.0794415416798359283, 0.0},
  {"classes: the first of two that are equally likely is the answer", LSTM_OUTPUT_CLASS, 3, {1.0, 1.0, 0.0}, {1.0, 0.0, 0.0}, {0.4223187982515182, 0.4223187982515182, 0.15536240349696362}, {-0.5776812017484818, 0.4223187982515182, 0.15536240349696361}, 0.8619948040582511, 1.0},
  {"classes: the second of them isn't", LSTM_OUTPUT_CLASS, 3, {1.0, 1.0, 0.0}, {0.0, 1.0, 0.0}, {0.4223187982515182, 0.4223187982515182, 0.15536240349696362}, {0.4223187982515182, -0.5776812017484818, 0.15536240349696361}, 0.8619948040582511, 0.0},
  {"classes: 0.7 + 0.2 + 0.1 is 1, but for the rounding", LSTM_OUTPUT_CLASS, 3, {0.0, 0.0, 0.0}, {0.7, 0.2, 0.1}, {0.3333333333333333, 0.3333333333333333, 0.3333333333333333}, {-0.36666666666666667, 0.13333333333333333, 0.23333333333333333}, 1.0986122886681098, 1.0},
  {"classes: a loss of 709, the largest whole number with a finite perplexity", LSTM_OUTPUT_CLASS, 2, {709.0, 0.0}, {0.0, 1.0}, {1.0, 0.0}, {1.0, -1.0}, 709.0, 0.0},
  {"classes: a very sure and wrong one", LSTM_OUTPUT_CLASS, 3, {1000.0, 0.0, -1000.0}, {0.0, 0.0, 1.0}, {1.0, 0.0, 0.0}, {1.0, 0.0, -1.0}, 2000.0, 0.0},
};

/**
 * What a model with a known raw output gives.
 */
struct known_result {

  /**
   * The first status that isn't LSTM_OK, or LSTM_OK.
   *
   * @var enum lstm_status status.
   */
  enum lstm_status status;

  /**
   * The output.
   *
   * @var double shown[MOST_OUTPUTS].
   */
  double shown[MOST_OUTPUTS];

  /**
   * The gradient by the bias of the output.
   *
   * @var double d_raw[MOST_OUTPUTS].
   */
  double d_raw[MOST_OUTPUTS];

  /**
   * The loss of the gradient.
   *
   * @var double loss.
   */
  double loss;

  /**
   * The loss and the share of right answers.
   *
   * @var struct lstm_measure measure.
   */
  struct lstm_measure measure;
};

/**
 * Run a model whose raw output is known: the weights of its output are 0, and the bias is the raw
 * output.
 *
 * @param enum lstm_output output
 *   The kind of output.
 * @param size_t count
 *   How many outputs there are.
 * @param const double *raw
 *   The raw output.
 * @param const double *expected
 *   What is expected.
 *
 * @return struct known_result
 *   Everything that the model gives.
 */
static struct known_result run_known_output(enum lstm_output output, size_t count, const double *raw, const double *expected) {
  const struct lstm_model_options options = {.input_size = 1, .states_size = 2, .output_size = count, .output = output, .learning_rate = 0.5, .gradient_limit = 1.0};
  struct known_result result = {.status = LSTM_NO_MEMORY, .loss = SAMPLE_UNTOUCHED, .measure = {.loss = SAMPLE_UNTOUCHED, .right_share = SAMPLE_UNTOUCHED}};
  struct lstm_model *model = sample_create_model(&options, 3);
  if (model == NULL) {
    return result;
  }
  const struct parameter_block weights = sample_model_block(model, "output, weight");
  const struct parameter_block bias = sample_model_block(model, "output, bias");
  num_clear(weights.values, weights.count);
  num_copy(raw, bias.values, count);
  double number = 0.5;
  double answer[MOST_OUTPUTS];
  num_copy(expected, answer, count);
  const struct matrix input = {.items = &number, .row_count = 1, .column_count = 1};
  const struct matrix expected_row = {.items = answer, .row_count = 1, .column_count = count};
  const struct lstm_example example = {.input = &input, .expected = &expected_row};
  struct matrix *shown = NULL;
  result.status = lstm_model_predict(model, &input, &shown);
  if (shown != NULL) {
    num_copy(shown->items, result.shown, count);
  }
  enum lstm_status status = lstm_model_compute_gradient(model, &example, &result.loss);
  result.status = (result.status == LSTM_OK) ? status : result.status;
  num_copy(bias.gradient, result.d_raw, count);
  status = lstm_model_measure(model, &example, 1, &result.measure);
  result.status = (result.status == LSTM_OK) ? status : result.status;
  matrix_destroy(&shown);
  lstm_model_destroy(&model);
  return result;
}

/**
 * Check a case of the table.
 *
 * @param const struct loss_case *known
 *   The case.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_loss(const struct loss_case *known) {
  const struct known_result result = run_known_output(known->output, known->count, known->raw, known->expected);
  struct unit_test_tolerance tolerance = unit_test_within(TOLERANCE);
  unit_test_begin_case(known->name);
  size_t failures = sample_check_status("the status", result.status, LSTM_OK);
  failures += unit_test_close_array("the output", tolerance, result.shown, known->shown, known->count);
  failures += unit_test_close_array("the gradient by the raw output", tolerance, result.d_raw, known->d_raw, known->count);
  failures += unit_test_close_value("the loss", tolerance, result.loss, known->loss);
  failures += unit_test_value("the loss of a measure is the same", result.measure.loss, result.loss);
  failures += unit_test_value("the share of right answers", result.measure.right_share, known->right_share);
  unit_test_end_case();
  return failures;
}

/**
 * Check that a sure and right answer keeps the digits of its tiny loss and of its tiny gradient.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_sure_answers(void) {
  // log(1 + exp(-40)), and 1 / (1 + exp(40)).
  static const double sure_loss = 4.2483542552915889863e-18;
  static const double sure_gradient = 4.2483542552915889773e-18;
  static const char *const names[] = {"a yes", "the first of two classes", "the last of two classes"};
  static const enum lstm_output outputs[] = {LSTM_OUTPUT_YES_NO, LSTM_OUTPUT_CLASS, LSTM_OUTPUT_CLASS};
  static const size_t right_classes[] = {0, 0, 1};
  size_t failures = 0;
  for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
    double raw[] = {0.0, 0.0};
    double expected[] = {0.0, 0.0};
    raw[right_classes[i]] = 40.0;
    expected[right_classes[i]] = 1.0;
    size_t count = (outputs[i] == LSTM_OUTPUT_CLASS) ? 2 : 1;
    const struct known_result result = run_known_output(outputs[i], count, raw, expected);
    struct unit_test_tolerance tolerance = unit_test_within_part(TOLERANCE);
    unit_test_begin_case(names[i]);
    failures += sample_check_status("sure and right: the status", result.status, LSTM_OK);
    failures += unit_test_close_value("sure and right: the loss", tolerance, result.loss, sure_loss);
    failures += unit_test_close_value("sure and right: the gradient", tolerance, result.d_raw[right_classes[i]], -sure_gradient);
    unit_test_end_case();
  }
  return failures;
}

/**
 * Check answers that are nearly one class: their small share isn't rounded away.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_nearly_one_class(void) {
  // The logits 40 and 0 give the losses 4.248e-18 and 40 + 4.248e-18.
  static const char *const names[] = {"the right class and a small share of the wrong one", "nearly 1 for the wrong class"};
  static const double expected[][2] = {{1.0, 5e-10}, {0.0, 0.9999999995}};
  static const double losses[] = {2.0000000004248354e-08, 39.99999998};
  static const double raw[] = {40.0, 0.0};
  size_t failures = 0;
  for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
    const struct known_result result = run_known_output(LSTM_OUTPUT_CLASS, 2, raw, expected[i]);
    struct unit_test_tolerance tolerance = unit_test_within_part(TOLERANCE);
    unit_test_begin_case(names[i]);
    failures += sample_check_status("the status", result.status, LSTM_OK);
    failures += unit_test_close_value("the loss", tolerance, result.loss, losses[i]);
    unit_test_end_case();
  }
  return failures;
}

/**
 * Check that the probabilities of the classes add up to 1 at every step.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_class_sum(void) {
  const struct lstm_model_options options = {.input_size = 3, .states_size = 8, .output_size = 12, .output = LSTM_OUTPUT_CLASS, .learning_rate = 0.5, .gradient_limit = 1.0};
  struct prng prng = prng_start(11);
  struct lstm_model *model = sample_create_model(&options, 11);
  struct matrix *input = sample_draw_steps(&prng, 20, 3);
  struct matrix *output = NULL;
  enum lstm_status status = lstm_model_predict(model, input, &output);
  struct unit_test_tolerance tolerance = unit_test_within(TOLERANCE);
  size_t right_count = 0;
  for (size_t step = 0; output != NULL && step < output->row_count; step++) {
    const double *row = matrix_view_row(output, step);
    double sum = num_sum(row, 12);
    right_count += unit_test_is_close(tolerance, sum, 1.0) ? 1 : 0;
  }
  matrix_destroy(&input);
  matrix_destroy(&output);
  lstm_model_destroy(&model);
  size_t failures = sample_check_status("20 steps with 12 classes: the status", status, LSTM_OK);
  return failures + unit_test_size("20 steps with 12 classes: the steps whose probabilities add up to 1", right_count, 20);
}

/** {@inheritdoc} */
size_t run_output_unit_tests(void) {
  size_t failures = 0;
  for (size_t i = 0; i < sizeof(loss_cases) / sizeof(loss_cases[0]); i++) {
    failures += check_loss(&loss_cases[i]);
  }
  failures += check_sure_answers();
  failures += check_nearly_one_class();
  failures += check_class_sum();
  return failures;
}
