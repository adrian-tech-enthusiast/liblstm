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
 * @file model_unit_tests.c
 * @brief The tests of a model: its updates, its predictions, its measures, and what it refuses.
 */

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <num.h>
#include <test.h>
#include <test_numbers.h>
#include "../src/cell.h"
#include "../src/model.h"
#include "../src/update.h"
#include "model_unit_tests.h"
#include "samples.h"

/**
 * The sizes of the model in most of these tests.
 */
#define INPUT_SIZE 2
#define STATES_SIZE 3
#define OUTPUT_SIZE 2

/**
 * How many sequences an update learns from.
 */
#define EXAMPLE_COUNT 3

/**
 * How far a loss or a weight may be from the one that a test works out.
 */
#define TOLERANCE 1e-14

/**
 * A model with sequences of several lengths.
 */
struct scene {

  /**
   * The model.
   *
   * @var struct lstm_model *model.
   */
  struct lstm_model *model;

  /**
   * The sequences.
   *
   * @var struct matrix *inputs[EXAMPLE_COUNT].
   */
  struct matrix *inputs[EXAMPLE_COUNT];

  /**
   * Their right answers.
   *
   * @var struct matrix *answers[EXAMPLE_COUNT].
   */
  struct matrix *answers[EXAMPLE_COUNT];

  /**
   * Both, as a training takes them.
   *
   * @var struct lstm_example examples[EXAMPLE_COUNT].
   */
  struct lstm_example examples[EXAMPLE_COUNT];
};

/**
 * Give the options of a model with the sizes above.
 *
 * @param enum lstm_output output
 *   The kind of output.
 * @param double gradient_limit
 *   The limit of the gradient.
 *
 * @return struct lstm_model_options
 *   The options.
 */
static struct lstm_model_options get_options(enum lstm_output output, double gradient_limit) {
  const struct lstm_model_options options = {.input_size = INPUT_SIZE, .states_size = STATES_SIZE, .output_size = OUTPUT_SIZE, .output = output, .learning_rate = 0.5, .gradient_limit = gradient_limit};
  return options;
}

/**
 * Create a model, and sequences of 3, 7 and 5 steps with an answer to the last 1, 4 and 5 of them.
 *
 * @param const struct lstm_model_options *options
 *   The options of the model.
 *
 * @return struct scene
 *   Both. free_scene() frees them.
 */
static struct scene create_scene(const struct lstm_model_options *options) {
  static const size_t step_counts[EXAMPLE_COUNT] = {3, 7, 5};
  static const size_t answer_counts[EXAMPLE_COUNT] = {1, 4, 5};
  struct prng prng = prng_start(77);
  struct scene scene = {.model = sample_create_model(options, 31)};
  for (size_t i = 0; i < EXAMPLE_COUNT; i++) {
    scene.inputs[i] = sample_draw_steps(&prng, step_counts[i], options->input_size);
    scene.answers[i] = sample_draw_answers(&prng, options->output, answer_counts[i], options->output_size);
    scene.examples[i] = (struct lstm_example){.input = scene.inputs[i], .expected = scene.answers[i]};
  }
  return scene;
}

/**
 * Free a model with its sequences.
 *
 * @param struct scene *scene
 *   Both.
 */
static void free_scene(struct scene *scene) {
  lstm_model_destroy(&scene->model);
  for (size_t i = 0; i < EXAMPLE_COUNT; i++) {
    matrix_destroy(&scene->inputs[i]);
    matrix_destroy(&scene->answers[i]);
  }
}

/**
 * Tell whether a model has some options.
 *
 * @param const struct lstm_model *model
 *   The model.
 * @param const struct lstm_model_options *expected
 *   The options.
 *
 * @return bool
 *   True when every one is the same.
 */
static bool has_options(const struct lstm_model *model, const struct lstm_model_options *expected) {
  const struct lstm_model_options options = lstm_model_options(model);
  bool has_sizes = (options.input_size == expected->input_size && options.states_size == expected->states_size && options.output_size == expected->output_size);
  bool has_numbers = (options.learning_rate == expected->learning_rate && options.gradient_limit == expected->gradient_limit);
  return has_sizes && has_numbers && options.output == expected->output;
}

/**
 * One kind of update.
 */
struct update_case {

  /**
   * What the case shows.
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
   * The limit of the gradient.
   *
   * @var double gradient_limit.
   */
  double gradient_limit;

  /**
   * True when the gradient is above it.
   *
   * @var bool is_limited.
   */
  bool is_limited;
};

/**
 * Check one update: the gradient of each sequence alone gives the mean, and the mean gives the new
 * weights.
 *
 * @param const struct update_case *known
 *   The case.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_update(const struct update_case *known) {
  const struct lstm_model_options options = get_options(known->output, known->gradient_limit);
  struct scene scene = create_scene(&options);
  struct sample_numbers expected = sample_model_weights(scene.model);
  const struct sample_numbers before = expected;
  double mean[SAMPLE_MOST_NUMBERS] = {0.0};
  double expected_loss = 0.0;
  size_t right_count = 0;
  for (size_t i = 0; i < EXAMPLE_COUNT; i++) {
    double loss = SAMPLE_UNTOUCHED;
    enum lstm_status status = lstm_model_compute_gradient(scene.model, &scene.examples[i], &loss);
    const struct sample_numbers gradient = sample_model_gradient(scene.model);
    right_count += (status == LSTM_OK) ? 1 : 0;
    expected_loss += loss / EXAMPLE_COUNT;
    num_add_multiple(1.0 / EXAMPLE_COUNT, gradient.items, mean, gradient.count);
  }
  double square_sum = num_dot_product(mean, mean, expected.count);
  double length = sqrt(square_sum);
  double factor = (length > known->gradient_limit) ? known->gradient_limit / length : 1.0;
  num_add_multiple(-0.5 * factor, mean, expected.items, expected.count);

  // A measure first: it gives the same loss, and changes nothing.
  struct lstm_measure measure = {.loss = SAMPLE_UNTOUCHED};
  enum lstm_status measure_status = lstm_model_measure(scene.model, scene.examples, EXAMPLE_COUNT, &measure);
  const struct sample_numbers measured = sample_model_weights(scene.model);
  double loss = SAMPLE_UNTOUCHED;
  enum lstm_status status = lstm_model_train(scene.model, scene.examples, EXAMPLE_COUNT, &loss);
  const struct sample_numbers weights = sample_model_weights(scene.model);
  struct unit_test_tolerance tolerance = unit_test_within(TOLERANCE);
  unit_test_begin_case(known->name);
  size_t failures = unit_test_size("the sequences that have a gradient", right_count, EXAMPLE_COUNT);
  failures += unit_test_bool("the gradient is above its limit", length > known->gradient_limit, known->is_limited);
  failures += sample_check_status("the status of a measure", measure_status, LSTM_OK);
  failures += unit_test_identical("the weights after a measure", measured.items, before.items, before.count);
  failures += sample_check_status("the status of the training", status, LSTM_OK);
  failures += unit_test_close_value("the loss", tolerance, loss, expected_loss);
  failures += unit_test_value("the loss of the measure before it", measure.loss, loss);
  failures += unit_test_size("the number of weights", weights.count, 80);
  failures += unit_test_close_array("the new weights", tolerance, weights.items, expected.items, weights.count);
  unit_test_end_case();
  free_scene(&scene);
  return failures;
}

/**
 * Check updates with each kind of output, below the limit, above it, and without one.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_updates(void) {
  static const struct update_case cases[] = {
    {"numbers without a limit", LSTM_OUTPUT_NUMBER, PARAMETER_NO_LIMIT, false},
    {"numbers over the limit", LSTM_OUTPUT_NUMBER, 0.05, true},
    {"yes or no within the limit", LSTM_OUTPUT_YES_NO, 100.0, false},
    {"yes or no over the limit", LSTM_OUTPUT_YES_NO, 0.01, true},
    {"classes without a limit", LSTM_OUTPUT_CLASS, PARAMETER_NO_LIMIT, false},
    {"classes over the limit", LSTM_OUTPUT_CLASS, 0.02, true},
  };
  size_t failures = 0;
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    failures += check_update(&cases[i]);
  }
  return failures;
}

/**
 * Check that one sequence is soon known by heart, and that its first steps don't count: they have
 * no answer.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_training(void) {
  const struct lstm_model_options options = {.input_size = 2, .states_size = 4, .output_size = 1, .output = LSTM_OUTPUT_YES_NO, .learning_rate = 1.0, .gradient_limit = PARAMETER_NO_LIMIT};
  struct prng prng = prng_start(70);
  struct lstm_model *model = sample_create_model(&options, 70);
  struct matrix *input = sample_draw_steps(&prng, 4, 2);
  double answers[] = {1.0, 0.0, 1.0};
  const struct matrix expected = {.items = answers, .row_count = 3, .column_count = 1};
  const struct lstm_example example = {.input = input, .expected = &expected};
  double first_loss = SAMPLE_UNTOUCHED;
  double loss = SAMPLE_UNTOUCHED;
  enum lstm_status status = lstm_model_train(model, &example, 1, &first_loss);
  for (size_t i = 0; i < 2000 && status == LSTM_OK; i++) {
    status = lstm_model_train(model, &example, 1, &loss);
  }
  struct lstm_measure measure = {.loss = SAMPLE_UNTOUCHED};
  enum lstm_status measure_status = lstm_model_measure(model, &example, 1, &measure);
  matrix_destroy(&input);
  lstm_model_destroy(&model);
  size_t failures = unit_test_report("2,000 trainings with one sequence", "each of them works", status == LSTM_OK && measure_status == LSTM_OK);
  failures += unit_test_report("2,000 trainings with one sequence", "the loss falls", first_loss > 0.1 && loss < 1e-3 && measure.loss < loss);
  return failures + unit_test_value("2,000 trainings with one sequence: the share of right answers", measure.right_share, 1.0);
}

/**
 * Check what a measure counts: every row of every example once, and each yes or no of a row.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_measures(void) {
  // Every weight is 0, so each output is 1/2, which counts as a yes, or the first of two classes.
  double steps[5] = {0.0};
  double yes_no[] = {1.0, 0.0, 1.0, 1.0, 1.0, 0.0};
  const struct matrix long_input = {.items = steps, .row_count = 5, .column_count = 1};
  const struct matrix short_input = {.items = steps, .row_count = 1, .column_count = 1};
  const struct matrix four_answers = {.items = yes_no, .row_count = 4, .column_count = 1};
  const struct matrix no_answer = {.items = &yes_no[1], .row_count = 1, .column_count = 1};
  const struct matrix three_pairs = {.items = yes_no, .row_count = 3, .column_count = 2};
  const struct matrix second_class = {.items = &yes_no[1], .row_count = 1, .column_count = 2};
  const struct lstm_example single[] = {{.input = &long_input, .expected = &four_answers}, {.input = &short_input, .expected = &no_answer}};
  const struct lstm_example pairs[] = {{.input = &long_input, .expected = &three_pairs}};
  const struct matrix first_class = {.items = yes_no, .row_count = 1, .column_count = 2};
  const struct lstm_example classes[] = {{.input = &short_input, .expected = &second_class}, {.input = &short_input, .expected = &first_class}};
  static const char *const names[] = {"four answers in five steps", "four answers, and one of another sequence", "three rows with two answers each", "two classes", "numbers, which are neither right nor wrong"};
  const struct lstm_example *const examples[] = {single, single, pairs, classes, single};
  static const size_t example_counts[] = {1, 2, 1, 2, 2};
  static const size_t output_sizes[] = {1, 1, 2, 2, 1};
  static const enum lstm_output outputs[] = {LSTM_OUTPUT_YES_NO, LSTM_OUTPUT_YES_NO, LSTM_OUTPUT_YES_NO, LSTM_OUTPUT_CLASS, LSTM_OUTPUT_NUMBER};

  // Three of the first four answers are a yes. The mean of the last case is that of 3/4 and 0.
  static const double right_shares[] = {0.75, 0.6, 4.0 / 6.0, 0.5, NAN};
  double log_of_2 = 0.69314718055994531;
  const double losses[] = {log_of_2, log_of_2, log_of_2, log_of_2, 0.375};
  struct unit_test_tolerance tolerance = unit_test_within(1e-15);
  size_t failures = 0;
  for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
    const struct lstm_model_options options = {.input_size = 1, .states_size = 1, .output_size = output_sizes[i], .output = outputs[i], .learning_rate = 0.0, .gradient_limit = 0.0};
    struct lstm_model *model = sample_create_model(&options, 1);
    sample_set_model(model, NULL);
    struct lstm_measure measure = {.loss = SAMPLE_UNTOUCHED};
    enum lstm_status status = lstm_model_measure(model, examples[i], example_counts[i], &measure);
    lstm_model_destroy(&model);
    unit_test_begin_case(names[i]);
    failures += sample_check_status("the status", status, LSTM_OK);
    failures += unit_test_close_value("the loss", tolerance, measure.loss, losses[i]);
    failures += unit_test_value("the share of right answers", measure.right_share, right_shares[i]);
    unit_test_end_case();
  }
  return failures;
}

/**
 * Check that the room of a model grows with the longest sequence, and changes no number.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_reused_room(void) {
  static const size_t step_counts[] = {3, 7, 2, 7, 1};
  static const size_t answer_counts[] = {3, 2, 2, 7, 1};
  const struct lstm_model_options options = get_options(LSTM_OUTPUT_NUMBER, PARAMETER_NO_LIMIT);
  struct prng prng = prng_start(50);
  struct lstm_model *small = sample_create_model(&options, 51);
  struct lstm_model *large = sample_create_model(&options, 51);
  enum lstm_status status = lstm_internal_model_reserve(large, 7);
  size_t failures = sample_check_status("room for 7 steps: the status", status, LSTM_OK);
  for (size_t i = 0; i < sizeof(step_counts) / sizeof(step_counts[0]); i++) {
    struct matrix *input = sample_draw_steps(&prng, step_counts[i], INPUT_SIZE);
    struct matrix *expected = sample_draw_answers(&prng, LSTM_OUTPUT_NUMBER, answer_counts[i], OUTPUT_SIZE);
    const struct lstm_example example = {.input = input, .expected = expected};
    enum lstm_status small_status = lstm_model_train(small, &example, 1, NULL);
    enum lstm_status large_status = lstm_model_train(large, &example, 1, NULL);
    const struct sample_numbers small_weights = sample_model_weights(small);
    const struct sample_numbers large_weights = sample_model_weights(large);
    unit_test_begin_numbered_case("sequences of 3, 7, 2, 7 and 1 steps, number", i);
    failures += unit_test_report("the training", "it works", small_status == LSTM_OK && large_status == LSTM_OK);
    failures += unit_test_identical("the room for steps changes no weight", small_weights.items, large_weights.items, small_weights.count);
    unit_test_end_case();
    matrix_destroy(&input);
    matrix_destroy(&expected);
  }
  failures += unit_test_size("the room of the outputs is that of the longest sequence", small->step_capacity, 7);
  failures += unit_test_size("the room of the cell is that of the longest sequence", small->cell->steps.capacity, 7);
  lstm_model_destroy(&small);
  lstm_model_destroy(&large);
  return failures;
}

/**
 * Check a gradient whose squares are too large for a double, and one of zeros.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_extreme_gradients(void) {
  const struct lstm_model_options options = {.input_size = 1, .states_size = 1, .output_size = 1, .output = LSTM_OUTPUT_NUMBER, .learning_rate = 0.5, .gradient_limit = 1.0};
  struct lstm_model *model = sample_create_model(&options, 31);
  sample_set_model(model, NULL);
  const struct parameter_block candidate = sample_model_block(model, "cell, candidate, weight");
  const struct parameter_block output_weight = sample_model_block(model, "output, weight");
  const struct parameter_block output_bias = sample_model_block(model, "output, bias");
  output_weight.values[0] = 1.0;
  double number = 1e200;
  double answer = 0.0;
  const struct matrix input = {.items = &number, .row_count = 1, .column_count = 1};
  const struct matrix expected = {.items = &answer, .row_count = 1, .column_count = 1};
  const struct lstm_example example = {.input = &input, .expected = &expected};

  // First the right answer: no loss, and no gradient.
  double loss = SAMPLE_UNTOUCHED;
  enum lstm_status status = lstm_model_train(model, &example, 1, &loss);
  size_t failures = sample_check_status("a gradient of zeros: the status", status, LSTM_OK);
  failures += unit_test_value("a gradient of zeros: the loss", loss, 0.0);
  failures += unit_test_value("a gradient of zeros: the weight of the candidate", candidate.values[0], 0.0);

  // Then the wrong one. The bias of the output has a gradient of 2, which is nothing beside the
  // other.
  answer = 1.0;
  status = lstm_model_train(model, &example, 1, &loss);
  struct unit_test_tolerance tolerance = unit_test_within(TOLERANCE);
  failures += sample_check_status("a gradient of 5e199: the status", status, LSTM_OK);
  failures += unit_test_value("a gradient of 5e199: the loss", loss, 1.0);
  failures += unit_test_close_value("a gradient of 5e199: the weight of the candidate", tolerance, candidate.values[0], 0.5);
  failures += unit_test_close_value("a gradient of 5e199: the bias of the output", tolerance, output_bias.values[0], 0.0);
  lstm_model_destroy(&model);
  return failures;
}

/**
 * Check what a model says to a gradient that is too large for a double, with a limit and without
 * one.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_infinite_gradients(void) {
  static const char *const names[] = {"a gradient that is too large, with a limit", "a gradient that is too large, without a limit"};
  static const double limits[] = {1.0, PARAMETER_NO_LIMIT};
  size_t failures = 0;
  for (size_t i = 0; i < 2; i++) {
    // The loss is 1e20. The gradient of the candidate's weight would be a quarter of 2e10 * 1e300.
    const struct lstm_model_options options = {.input_size = 1, .states_size = 1, .output_size = 1, .output = LSTM_OUTPUT_NUMBER, .learning_rate = 0.5, .gradient_limit = limits[i]};
    struct lstm_model *model = sample_create_model(&options, 31);
    sample_set_model(model, NULL);
    const struct parameter_block output_weight = sample_model_block(model, "output, weight");
    output_weight.values[0] = 1.0;
    const struct sample_numbers before = sample_model_weights(model);
    double number = 1e300;
    double answer = 1e10;
    const struct matrix input = {.items = &number, .row_count = 1, .column_count = 1};
    const struct matrix expected = {.items = &answer, .row_count = 1, .column_count = 1};
    const struct lstm_example example = {.input = &input, .expected = &expected};
    double loss = SAMPLE_UNTOUCHED;
    struct lstm_measure measure = {.loss = SAMPLE_UNTOUCHED};
    enum lstm_status train_status = lstm_model_train(model, &example, 1, &loss);
    enum lstm_status gradient_status = lstm_model_compute_gradient(model, &example, &loss);
    enum lstm_status measure_status = lstm_model_measure(model, &example, 1, &measure);
    const struct sample_numbers after = sample_model_weights(model);
    unit_test_begin_case(names[i]);
    failures += sample_check_status("the status of the training", train_status, LSTM_RESULT_NOT_FINITE);
    failures += sample_check_status("the status of the gradient", gradient_status, LSTM_RESULT_NOT_FINITE);
    failures += sample_check_status("the status of a measure, which needs no gradient", measure_status, LSTM_OK);
    failures += unit_test_identical("the weights are as they were", after.items, before.items, before.count);
    failures += unit_test_value("the loss is as it was", loss, SAMPLE_UNTOUCHED);
    unit_test_end_case();
    lstm_model_destroy(&model);
  }
  return failures;
}

/**
 * Check every weight and every bias at the end of the range of a double.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_update_range(void) {
  const struct lstm_model_options options = {.input_size = 1, .states_size = 2, .output_size = 1, .output = LSTM_OUTPUT_NUMBER, .learning_rate = 1.0, .gradient_limit = PARAMETER_NO_LIMIT};
  struct lstm_model *model = sample_create_model(&options, 43);
  struct parameter_block blocks[SAMPLE_MOST_BLOCKS];
  size_t block_count = lstm_model_list_parameters(model, blocks, SAMPLE_MOST_BLOCKS);
  size_t failures = unit_test_size("the blocks of a model", block_count, 10);
  for (size_t i = 0; i < block_count; i++) {
    double *weight = &blocks[i].values[blocks[i].count - 1];
    double *slope = &blocks[i].gradient[blocks[i].count - 1];

    // 1.5e308 + 1.5e308 is too large for a double, and 1.5e308 - 1.5e308 is 0.
    *weight = 1.5e308;
    *slope = -1.5e308;
    bool is_over = lstm_internal_update_is_finite(1.0, blocks, block_count);
    *slope = 1.5e308;
    bool is_within = lstm_internal_update_is_finite(1.0, blocks, block_count);
    lstm_internal_update_run(1.0, blocks, block_count);
    unit_test_begin_case(blocks[i].name);
    failures += unit_test_bool("an update over the end of the range is finite", is_over, false);
    failures += unit_test_bool("an update from the end of the range is finite", is_within, true);
    failures += unit_test_value("the weight after it", *weight, 0.0);
    unit_test_end_case();
    *slope = 0.0;
  }
  lstm_model_destroy(&model);
  return failures;
}

/**
 * Check the options of a model, and that a changed learning rate is the one of the next update.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_learning_rate(void) {
  struct lstm_model_options options = get_options(LSTM_OUTPUT_YES_NO, 0.25);
  struct scene scene = create_scene(&options);
  bool has_same_options = has_options(scene.model, &options);
  size_t failures = unit_test_report("the options of a new model", "they are those of its creation", has_same_options);

  // Two models that differ in nothing but the way to their learning rate.
  options.learning_rate = 0.125;
  struct lstm_model *other = sample_create_model(&options, 31);
  const struct sample_numbers before = sample_model_weights(other);
  enum lstm_status status = lstm_model_set_learning_rate(scene.model, 0.125);
  has_same_options = has_options(scene.model, &options);
  failures += unit_test_report("a changed learning rate", "the other options stay", status == LSTM_OK && has_same_options);
  status = lstm_model_train(scene.model, scene.examples, EXAMPLE_COUNT, NULL);
  enum lstm_status other_status = lstm_model_train(other, scene.examples, EXAMPLE_COUNT, NULL);
  const struct sample_numbers weights = sample_model_weights(scene.model);
  const struct sample_numbers other_weights = sample_model_weights(other);
  failures += unit_test_report("a changed learning rate", "both models learn", status == LSTM_OK && other_status == LSTM_OK);
  failures += unit_test_identical("a changed learning rate: the next update uses it", weights.items, other_weights.items, weights.count);
  bool is_same = sample_are_same(&weights, &before);
  failures += unit_test_bool("a changed learning rate: the weights are as before", is_same, false);

  static const double wrong_rates[] = {-0.5, NAN, INFINITY, 0.0};
  static const char *const names[] = {"a negative learning rate", "a learning rate that isn't a number", "an infinite learning rate", "a learning rate of 0"};
  for (size_t i = 0; i < sizeof(wrong_rates) / sizeof(wrong_rates[0]); i++) {
    status = lstm_model_set_learning_rate(scene.model, wrong_rates[i]);
    sample_begin_case("lstm_model_set_learning_rate()", names[i]);
    failures += sample_check_status("the status", status, LSTM_BAD_ARGUMENT);
    has_same_options = has_options(scene.model, &options);
    failures += unit_test_report("the model", "it keeps its own", has_same_options);
    unit_test_end_case();
  }
  status = lstm_model_set_learning_rate(NULL, 0.5);
  failures += sample_check_status("a learning rate without a model: the status", status, LSTM_BAD_ARGUMENT);
  const struct lstm_model_options no_options = {.input_size = 0};
  has_same_options = has_options(NULL, &no_options);
  failures += unit_test_report("the options of no model", "all of them are 0", has_same_options);
  lstm_model_destroy(&other);
  free_scene(&scene);
  return failures;
}

/**
 * Check models whose own training is switched off, with a learning rate or a limit of 0: another
 * optimizer trains them.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_switched_off(void) {
  static const char *const names[] = {"a learning rate of 0", "a gradient limit of 0"};
  size_t failures = 0;
  for (size_t i = 0; i < 2; i++) {
    struct lstm_model_options options = get_options(LSTM_OUTPUT_YES_NO, (i == 0) ? 1.0 : 0.0);
    options.learning_rate = (i == 0) ? 0.0 : 0.5;
    struct scene scene = create_scene(&options);
    const struct sample_numbers before = sample_model_weights(scene.model);
    double loss = SAMPLE_UNTOUCHED;
    double gradient_loss = SAMPLE_UNTOUCHED;
    struct lstm_measure measure = {.loss = SAMPLE_UNTOUCHED};
    enum lstm_status train_status = lstm_model_train(scene.model, scene.examples, EXAMPLE_COUNT, &loss);
    const struct sample_numbers after = sample_model_weights(scene.model);
    enum lstm_status gradient_status = lstm_model_compute_gradient(scene.model, &scene.examples[1], &gradient_loss);
    enum lstm_status measure_status = lstm_model_measure(scene.model, &scene.examples[1], 1, &measure);
    unit_test_begin_case(names[i]);
    failures += sample_check_status("the status of a training", train_status, LSTM_BAD_ARGUMENT);
    failures += unit_test_identical("the weights are as they were", after.items, before.items, before.count);
    failures += unit_test_value("the loss is as it was", loss, SAMPLE_UNTOUCHED);
    failures += sample_check_status("the status of a gradient", gradient_status, LSTM_OK);
    failures += sample_check_status("the status of a measure", measure_status, LSTM_OK);
    failures += unit_test_value("both have the same loss", gradient_loss, measure.loss);
    unit_test_end_case();
    free_scene(&scene);
  }
  return failures;
}

/**
 * Check that a prediction has a row for each step, and that no sequence changes the next one.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_predictions(void) {
  static const char *const names[] = {"the prediction of numbers, sequence", "the prediction of a yes or no, sequence", "the prediction of classes, sequence"};
  size_t failures = 0;
  for (size_t output = 0; output < 3; output++) {
    const struct lstm_model_options options = get_options((enum lstm_output)output, PARAMETER_NO_LIMIT);
    struct scene scene = create_scene(&options);
    const struct sample_numbers before = sample_model_weights(scene.model);

    // Two rounds, so that each sequence comes after a longer one and after a shorter one. The new
    // model has seen none before.
    for (size_t i = 0; i < 2 * EXAMPLE_COUNT; i++) {
      const struct matrix *input = scene.inputs[i % EXAMPLE_COUNT];
      struct lstm_model *new_model = sample_create_model(&options, 31);
      struct matrix *prediction = NULL;
      struct matrix *expected = NULL;
      enum lstm_status status = lstm_model_predict(scene.model, input, &prediction);
      enum lstm_status new_status = lstm_model_predict(new_model, input, &expected);
      unit_test_begin_numbered_case(names[output], i);
      failures += unit_test_report("the two models", "they predict", status == LSTM_OK && new_status == LSTM_OK);
      bool has_both = (prediction != NULL && expected != NULL);
      bool has_rows = (has_both && prediction->row_count == input->row_count && prediction->column_count == OUTPUT_SIZE);
      failures += unit_test_report("the prediction", "it has a row for each step", has_rows);
      if (has_rows) {
        failures += unit_test_identical("a model that has seen others gives the same", prediction->items, expected->items, input->row_count * OUTPUT_SIZE);
      }
      unit_test_end_case();
      matrix_destroy(&prediction);
      matrix_destroy(&expected);
      lstm_model_destroy(&new_model);
    }
    const struct sample_numbers after = sample_model_weights(scene.model);
    unit_test_begin_numbered_case("predictions of the kind", output);
    failures += unit_test_identical("the weights are as they were", after.items, before.items, before.count);
    unit_test_end_case();
    free_scene(&scene);
  }
  return failures;
}

/**
 * Options that a new model refuses.
 */
struct refused_options {

  /**
   * What is wrong.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * What the library says.
   *
   * @var enum lstm_status status.
   */
  enum lstm_status status;

  /**
   * The options.
   *
   * @var struct lstm_model_options options.
   */
  struct lstm_model_options options;
};

/**
 * Check the options that a new model refuses, and those at the edge that it takes.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_refused_options(void) {
  static const struct refused_options cases[] = {
    {"options that are only set to zero", LSTM_BAD_ARGUMENT, {.input_size = 0}},
    {"no input", LSTM_BAD_ARGUMENT, {.input_size = 0, .states_size = 1, .output_size = 1}},
    {"no states", LSTM_BAD_ARGUMENT, {.input_size = 1, .states_size = 0, .output_size = 1}},
    {"no output", LSTM_BAD_ARGUMENT, {.input_size = 1, .states_size = 1, .output_size = 0}},
    {"the kind behind the last one", LSTM_BAD_ARGUMENT, {.input_size = 1, .states_size = 1, .output_size = 1, .output = (enum lstm_output)3}},
    {"the kind before the first one", LSTM_BAD_ARGUMENT, {.input_size = 1, .states_size = 1, .output_size = 1, .output = (enum lstm_output)-1}},
    {"a negative learning rate", LSTM_BAD_ARGUMENT, {.input_size = 1, .states_size = 1, .output_size = 1, .learning_rate = -0.1}},
    {"a learning rate that isn't a number", LSTM_BAD_ARGUMENT, {.input_size = 1, .states_size = 1, .output_size = 1, .learning_rate = NAN}},
    {"an infinite learning rate", LSTM_BAD_ARGUMENT, {.input_size = 1, .states_size = 1, .output_size = 1, .learning_rate = INFINITY}},
    {"a negative limit", LSTM_BAD_ARGUMENT, {.input_size = 1, .states_size = 1, .output_size = 1, .gradient_limit = -1.0}},
    {"a limit that isn't a number", LSTM_BAD_ARGUMENT, {.input_size = 1, .states_size = 1, .output_size = 1, .gradient_limit = NAN}},
    {"an input that is too large", LSTM_TOO_LARGE, {.input_size = SIZE_MAX, .states_size = 1, .output_size = 1}},
    {"an output that is too large", LSTM_TOO_LARGE, {.input_size = 1, .states_size = 4, .output_size = SIZE_MAX / 16}},
  };
  double number = 0.5;
  struct unit_test_planned_numbers numbers = {.numbers = &number, .count = 1, .given_count = 0};
  size_t failures = 0;
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    struct lstm_model *model = NULL;
    enum lstm_status status = lstm_model_create(&cases[i].options, unit_test_next_number, &numbers, &model);
    sample_begin_case("a new model", cases[i].name);
    failures += sample_check_status("the status", status, cases[i].status);
    failures += unit_test_null("the model", model);
    unit_test_end_case();
  }
  const struct lstm_model_options options = get_options(LSTM_OUTPUT_CLASS, PARAMETER_NO_LIMIT);
  struct lstm_model *model = sample_create_model(&options, 1);
  struct lstm_model *kept = model;
  enum lstm_status status = lstm_model_create(NULL, unit_test_next_number, &numbers, &model);
  lstm_model_destroy(&kept);
  failures += sample_check_status("a model without options: the status", status, LSTM_BAD_ARGUMENT);
  failures += unit_test_null("a model without options", model);
  status = lstm_model_create(&options, NULL, NULL, &model);
  failures += sample_check_status("a model without a generator: the status", status, LSTM_BAD_ARGUMENT);
  failures += unit_test_null("a model without a generator", model);
  status = lstm_model_create(&options, unit_test_next_number, &numbers, NULL);
  failures += sample_check_status("a model without a place: the status", status, LSTM_BAD_ARGUMENT);
  return failures + unit_test_size("the refused models draw no number", numbers.given_count, 0);
}

/**
 * Use a model with examples of which one is wrong: nothing that a program sees may change.
 *
 * @param const struct scene *scene
 *   The model with its sequences.
 * @param const char *group
 *   The first part of the name of the case.
 * @param const char *name
 *   The second part. Together they say what is wrong.
 * @param const struct lstm_example *wrong
 *   The example. It stands behind two right ones, and then in front of them.
 * @param enum lstm_status expected_status
 *   What the model has to say.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t refuse_example(const struct scene *scene, const char *group, const char *name, const struct lstm_example *wrong, enum lstm_status expected_status) {
  const struct lstm_example examples[] = {scene->examples[0], scene->examples[1], *wrong};
  const struct lstm_example turned_examples[] = {*wrong, scene->examples[1], scene->examples[0]};
  const struct sample_numbers before = sample_model_weights(scene->model);
  double loss = SAMPLE_UNTOUCHED;
  struct lstm_measure measure = {.loss = SAMPLE_UNTOUCHED, .right_share = SAMPLE_UNTOUCHED};
  enum lstm_status train_status = lstm_model_train(scene->model, examples, EXAMPLE_COUNT, &loss);
  enum lstm_status turned_status = lstm_model_train(scene->model, turned_examples, EXAMPLE_COUNT, &loss);
  enum lstm_status gradient_status = lstm_model_compute_gradient(scene->model, wrong, &loss);
  enum lstm_status measure_status = lstm_model_measure(scene->model, examples, EXAMPLE_COUNT, &measure);
  const struct sample_numbers after = sample_model_weights(scene->model);
  sample_begin_case(group, name);
  size_t failures = sample_check_status("the status of a training", train_status, expected_status);
  failures += sample_check_status("the status of a training with the examples turned around", turned_status, expected_status);
  failures += sample_check_status("the status of a gradient", gradient_status, expected_status);
  failures += sample_check_status("the status of a measure", measure_status, expected_status);
  failures += unit_test_identical("the weights are as they were", after.items, before.items, before.count);
  failures += unit_test_value("the loss is as it was", loss, SAMPLE_UNTOUCHED);
  failures += unit_test_report("the measure", "it is as it was", measure.loss == SAMPLE_UNTOUCHED && measure.right_share == SAMPLE_UNTOUCHED);
  unit_test_end_case();
  return failures;
}

/**
 * An example that no model of this file can use.
 */
struct wrong_example {

  /**
   * What is wrong.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * What the model says.
   *
   * @var enum lstm_status status.
   */
  enum lstm_status status;

  /**
   * The example.
   *
   * @var struct lstm_example example.
   */
  struct lstm_example example;
};

/**
 * Check the shapes of an example that a model refuses.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_wrong_shapes(void) {
  // All numbers are 0, which is a finite number and a sure no.
  double zeros[40] = {0.0};
  const struct matrix input = {.items = zeros, .row_count = 5, .column_count = INPUT_SIZE};
  const struct matrix answer = {.items = zeros, .row_count = 5, .column_count = OUTPUT_SIZE};
  const struct matrix no_rows = {.items = zeros, .row_count = 0, .column_count = 2};
  const struct matrix one_column = {.items = zeros, .row_count = 5, .column_count = 1};
  const struct matrix three_columns = {.items = zeros, .row_count = 5, .column_count = 3};
  const struct matrix six_rows = {.items = zeros, .row_count = 6, .column_count = OUTPUT_SIZE};
  const struct matrix no_array = {.items = NULL, .row_count = 5, .column_count = 2};
  const struct wrong_example tests[] = {
    {"no input", LSTM_BAD_ARGUMENT, {.input = NULL, .expected = &answer}},
    {"an input without a step", LSTM_BAD_ARGUMENT, {.input = &no_rows, .expected = &answer}},
    {"an input with too few columns", LSTM_BAD_ARGUMENT, {.input = &one_column, .expected = &answer}},
    {"an input with too many columns", LSTM_BAD_ARGUMENT, {.input = &three_columns, .expected = &answer}},
    {"an input without its array", LSTM_BAD_ARGUMENT, {.input = &no_array, .expected = &answer}},
    {"no expected output", LSTM_BAD_ARGUMENT, {.input = &input, .expected = NULL}},
    {"an expected output without a row", LSTM_BAD_ARGUMENT, {.input = &input, .expected = &no_rows}},
    {"an expected output with too few columns", LSTM_BAD_ARGUMENT, {.input = &input, .expected = &one_column}},
    {"an expected output with too many columns", LSTM_BAD_ARGUMENT, {.input = &input, .expected = &three_columns}},
    {"more expected outputs than steps", LSTM_BAD_ARGUMENT, {.input = &input, .expected = &six_rows}},
    {"an expected output without its array", LSTM_BAD_ARGUMENT, {.input = &input, .expected = &no_array}},
  };
  const struct lstm_model_options options = get_options(LSTM_OUTPUT_YES_NO, PARAMETER_NO_LIMIT);
  struct scene scene = create_scene(&options);
  size_t failures = 0;
  for (size_t i = 0; i < sizeof(tests) / sizeof(tests[0]); i++) {
    failures += refuse_example(&scene, "an example", tests[i].name, &tests[i].example, tests[i].status);
  }
  free_scene(&scene);
  return failures;
}

/**
 * An expected output with a number that its kind can't have.
 */
struct wrong_answer {

  /**
   * What is wrong.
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
   * The wrong row of the expected output, which has a right row too.
   *
   * @var double numbers[OUTPUT_SIZE].
   */
  double numbers[OUTPUT_SIZE];

  /**
   * What the model says.
   *
   * @var enum lstm_status status.
   */
  enum lstm_status status;
};

/**
 * Check the numbers of an example that a model refuses, and those at the edge that it takes.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_wrong_numbers(void) {
  static const struct wrong_answer tests[] = {
    {"numbers: an expected output that isn't a number", LSTM_OUTPUT_NUMBER, {0.0, NAN}, LSTM_NOT_FINITE},
    {"numbers: an infinite expected output", LSTM_OUTPUT_NUMBER, {-INFINITY, 0.0}, LSTM_NOT_FINITE},
    {"yes or no: an expected output that isn't a number", LSTM_OUTPUT_YES_NO, {0.0, NAN}, LSTM_NOT_FINITE},
    {"yes or no: a yes above 1", LSTM_OUTPUT_YES_NO, {0.0, 1.0009765625}, LSTM_NO_PROBABILITY},
    {"yes or no: a no below 0", LSTM_OUTPUT_YES_NO, {0.0, -0.0009765625}, LSTM_NO_PROBABILITY},
    {"classes: an expected output that isn't a number", LSTM_OUTPUT_CLASS, {1.0, NAN}, LSTM_NOT_FINITE},
    {"classes: the sum is too large", LSTM_OUTPUT_CLASS, {0.5, 0.50000001}, LSTM_NO_PROBABILITY},
    {"classes: the sum is too small", LSTM_OUTPUT_CLASS, {0.5, 0.49999999}, LSTM_NO_PROBABILITY},
    {"classes: no class at all", LSTM_OUTPUT_CLASS, {0.0, 0.0}, LSTM_NO_PROBABILITY},
    {"classes: shares outside of 0 to 1 whose sum is 1", LSTM_OUTPUT_CLASS, {1.5, -0.5}, LSTM_NO_PROBABILITY},
  };
  double steps[] = {0.0, 0.5, -0.5, 1.0};
  const struct matrix input = {.items = steps, .row_count = 2, .column_count = INPUT_SIZE};
  size_t failures = 0;
  for (size_t i = 0; i < sizeof(tests) / sizeof(tests[0]); i++) {
    const struct lstm_model_options options = get_options(tests[i].output, PARAMETER_NO_LIMIT);
    struct scene scene = create_scene(&options);
    double numbers[] = {1.0, 0.0, tests[i].numbers[0], tests[i].numbers[1]};
    double turned_numbers[] = {tests[i].numbers[0], tests[i].numbers[1], 1.0, 0.0};
    const struct matrix expected = {.items = numbers, .row_count = 2, .column_count = OUTPUT_SIZE};
    const struct matrix turned = {.items = turned_numbers, .row_count = 2, .column_count = OUTPUT_SIZE};
    const struct lstm_example wrong = {.input = &input, .expected = &expected};
    const struct lstm_example wrong_first = {.input = &input, .expected = &turned};
    failures += refuse_example(&scene, tests[i].name, "in the last row", &wrong, tests[i].status);
    failures += refuse_example(&scene, tests[i].name, "in the first row", &wrong_first, tests[i].status);

    // The input is looked at too, up to its last number.
    num_copy(numbers, &numbers[2], OUTPUT_SIZE);
    steps[3] = (double)NAN;
    failures += refuse_example(&scene, tests[i].name, "a right one, and an input whose last number is NaN", &wrong, LSTM_NOT_FINITE);
    steps[3] = 1.0;
    enum lstm_status status = lstm_model_train(scene.model, &wrong, 1, NULL);
    unit_test_begin_case(tests[i].name);
    failures += sample_check_status("the same example with right numbers", status, LSTM_OK);
    unit_test_end_case();
    free_scene(&scene);
  }
  return failures;
}

/**
 * Check the calls of a model with something missing.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_refused_arguments(void) {
  const struct lstm_model_options options = get_options(LSTM_OUTPUT_YES_NO, PARAMETER_NO_LIMIT);
  struct scene scene = create_scene(&options);
  const struct sample_numbers before = sample_model_weights(scene.model);
  struct lstm_measure measure = {.loss = SAMPLE_UNTOUCHED};
  double loss = SAMPLE_UNTOUCHED;
  const struct matrix no_array = {.items = NULL, .row_count = 9, .column_count = INPUT_SIZE};
  const enum lstm_status statuses[] = {
    lstm_model_train(NULL, scene.examples, EXAMPLE_COUNT, &loss),
    lstm_model_train(scene.model, NULL, EXAMPLE_COUNT, &loss),
    lstm_model_train(scene.model, scene.examples, 0, &loss),
    lstm_model_measure(NULL, scene.examples, EXAMPLE_COUNT, &measure),
    lstm_model_measure(scene.model, NULL, EXAMPLE_COUNT, &measure),
    lstm_model_measure(scene.model, scene.examples, 0, &measure),
    lstm_model_measure(scene.model, scene.examples, EXAMPLE_COUNT, NULL),
    lstm_model_compute_gradient(NULL, scene.examples, &loss),
    lstm_model_compute_gradient(scene.model, NULL, &loss),
    lstm_model_predict(scene.model, scene.inputs[0], NULL),
  };
  size_t failures = 0;
  for (size_t i = 0; i < sizeof(statuses) / sizeof(statuses[0]); i++) {
    unit_test_begin_numbered_case("something is missing, call", i);
    failures += sample_check_status("the status", statuses[i], LSTM_BAD_ARGUMENT);
    unit_test_end_case();
  }
  failures += unit_test_report("the calls with something missing", "the loss and the measure are as they were", loss == SAMPLE_UNTOUCHED && measure.loss == SAMPLE_UNTOUCHED);

  // The predictions.
  static const char *const names[] = {"a prediction without a model", "a prediction without an input", "a prediction with an input without its array"};
  struct lstm_model *const models[] = {NULL, scene.model, scene.model};
  const struct matrix *const inputs[] = {scene.inputs[0], NULL, &no_array};
  for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
    double number = 0.0;
    struct matrix other = {.items = &number, .row_count = 1, .column_count = 1};
    struct matrix *output = &other;
    enum lstm_status status = lstm_model_predict(models[i], inputs[i], &output);
    unit_test_begin_case(names[i]);
    failures += sample_check_status("the status", status, LSTM_BAD_ARGUMENT);
    failures += unit_test_null("the output", output);
    unit_test_end_case();
  }

  // None of them has changed the model. Without a place for the loss, the training works.
  const struct sample_numbers after = sample_model_weights(scene.model);
  failures += unit_test_identical("the calls with something missing: the weights", after.items, before.items, before.count);
  enum lstm_status status = lstm_model_train(scene.model, scene.examples, EXAMPLE_COUNT, NULL);
  enum lstm_status gradient_status = lstm_model_compute_gradient(scene.model, scene.examples, NULL);
  const struct sample_numbers trained = sample_model_weights(scene.model);
  failures += unit_test_report("without a place for the loss", "a training and a gradient work", status == LSTM_OK && gradient_status == LSTM_OK);
  bool is_same = sample_are_same(&trained, &before);
  failures += unit_test_bool("without a place for the loss: the weights are as before", is_same, false);
  free_scene(&scene);
  return failures;
}

/**
 * Check the list of a model's parameters, and a model that is gone.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_list_and_end(void) {
  const struct lstm_model_options options = get_options(LSTM_OUTPUT_YES_NO, PARAMETER_NO_LIMIT);
  struct lstm_model *model = sample_create_model(&options, 1);
  struct parameter_block blocks[10];
  size_t listed_count = lstm_model_list_parameters(model, NULL, 0);
  size_t failures = unit_test_size("the blocks of a model: their number", listed_count, 10);
  listed_count = lstm_model_list_parameters(model, blocks, 9);
  failures += unit_test_size("the blocks of a model: no room for the last one", listed_count, 0);
  listed_count = lstm_model_list_parameters(NULL, blocks, 10);
  failures += unit_test_size("the blocks of no model", listed_count, 0);
  lstm_model_destroy(&model);
  failures += unit_test_null("a model that is destroyed", model);
  lstm_model_destroy(&model);
  lstm_model_destroy(NULL);
  return failures;
}

/**
 * Check results that are too large for a double: an output, a loss, and a new weight.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_infinite_results(void) {
  const struct lstm_model_options options = get_options(LSTM_OUTPUT_NUMBER, PARAMETER_NO_LIMIT);
  struct scene scene = create_scene(&options);
  const struct parameter_block bias = sample_model_block(scene.model, "output, bias");

  // An output of 1e200: its squared error is too large for a double.
  bias.values[1] = 1e200;
  size_t failures = refuse_example(&scene, "a result", "an infinite loss", &scene.examples[2], LSTM_RESULT_NOT_FINITE);

  // An output of 1e308, and -1e308 is expected: even the difference is too large.
  double far_numbers[] = {0.0, -1e308};
  const struct matrix far_answer = {.items = far_numbers, .row_count = 1, .column_count = OUTPUT_SIZE};
  const struct lstm_example far_example = {.input = scene.inputs[0], .expected = &far_answer};
  bias.values[1] = 1e308;
  failures += refuse_example(&scene, "a result", "an infinite difference", &far_example, LSTM_RESULT_NOT_FINITE);

  // An output that is infinite itself.
  bias.values[1] = (double)INFINITY;
  failures += refuse_example(&scene, "a result", "an infinite output", &scene.examples[2], LSTM_RESULT_NOT_FINITE);
  struct matrix *output = NULL;
  enum lstm_status status = lstm_model_predict(scene.model, scene.inputs[0], &output);
  failures += sample_check_status("the prediction of an infinite output: the status", status, LSTM_RESULT_NOT_FINITE);
  failures += unit_test_null("the prediction of an infinite output", output);

  // An error of about 1e10, and the largest learning rate: the new weights would be infinite.
  bias.values[1] = 1e10;
  const struct sample_numbers before = sample_model_weights(scene.model);
  double loss = SAMPLE_UNTOUCHED;
  status = lstm_model_set_learning_rate(scene.model, DBL_MAX);
  failures += sample_check_status("the largest learning rate: the status", status, LSTM_OK);
  status = lstm_model_train(scene.model, scene.examples, EXAMPLE_COUNT, &loss);
  const struct sample_numbers after = sample_model_weights(scene.model);
  failures += sample_check_status("an infinite weight: the status", status, LSTM_RESULT_NOT_FINITE);
  failures += unit_test_identical("an infinite weight: the weights are as they were", after.items, before.items, before.count);
  failures += unit_test_value("an infinite weight: the loss is as it was", loss, SAMPLE_UNTOUCHED);
  free_scene(&scene);
  return failures;
}

/**
 * Check a sequence whose states aren't finite: infinite weights have no product with a state of 0.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_infinite_states(void) {
  const struct lstm_model_options options = get_options(LSTM_OUTPUT_NUMBER, PARAMETER_NO_LIMIT);
  struct scene scene = create_scene(&options);
  const struct parameter_block gate = sample_model_block(scene.model, "cell, output gate, weight");
  num_fill((double)INFINITY, gate.values, gate.count);
  size_t failures = refuse_example(&scene, "a result", "states that aren't finite", &scene.examples[2], LSTM_RESULT_NOT_FINITE);
  struct matrix *output = NULL;
  enum lstm_status status = lstm_model_predict(scene.model, scene.inputs[0], &output);
  failures += sample_check_status("the prediction from states that aren't finite: the status", status, LSTM_RESULT_NOT_FINITE);
  failures += unit_test_null("the prediction from states that aren't finite", output);
  free_scene(&scene);
  return failures;
}

/**
 * Check a sequence of which one step in the middle has an infinite output. The right steps behind
 * it don't hide that.
 *
 * Two gates are open and the forget gate is shut. So both states are 0 after an input of 0, and
 * about 0.76 after one of 1. Two of the largest weights make more of that than a double can hold.
 *
 * @return size_t
 *   The number of failed checks.
 */
static size_t check_one_infinite_step(void) {
  const struct lstm_model_options options = {.input_size = 1, .states_size = 2, .output_size = 1, .output = LSTM_OUTPUT_NUMBER};
  struct lstm_model *model = sample_create_model(&options, 1);
  sample_set_model(model, NULL);
  const struct parameter_block forget_bias = sample_model_block(model, "cell, forget gate, bias");
  const struct parameter_block input_bias = sample_model_block(model, "cell, input gate, bias");
  const struct parameter_block output_bias = sample_model_block(model, "cell, output gate, bias");
  const struct parameter_block candidate = sample_model_block(model, "cell, candidate, weight");
  const struct parameter_block output_weights = sample_model_block(model, "output, weight");
  static const double candidate_weights[] = {50.0, 0.0, 0.0, 50.0, 0.0, 0.0};
  num_copy(candidate_weights, candidate.values, candidate.count);
  num_fill(-800.0, forget_bias.values, 2);
  num_fill(800.0, input_bias.values, 2);
  num_fill(800.0, output_bias.values, 2);
  num_fill(DBL_MAX, output_weights.values, 2);
  double steps[] = {0.0, 0.0, 0.0};
  const struct matrix input = {.items = steps, .row_count = 3, .column_count = 1};
  struct matrix *output = NULL;
  enum lstm_status status = lstm_model_predict(model, &input, &output);
  size_t failures = sample_check_status("three steps with a finite output: the status", status, LSTM_OK);
  matrix_destroy(&output);
  steps[1] = 1.0;
  status = lstm_model_predict(model, &input, &output);
  failures += sample_check_status("an infinite output in the middle: the status", status, LSTM_RESULT_NOT_FINITE);
  failures += unit_test_null("an infinite output in the middle", output);
  matrix_destroy(&output);
  lstm_model_destroy(&model);
  return failures;
}

/** {@inheritdoc} */
size_t run_model_unit_tests(void) {
  size_t failures = check_updates();
  failures += check_training();
  failures += check_measures();
  failures += check_reused_room();
  failures += check_extreme_gradients();
  failures += check_infinite_gradients();
  failures += check_update_range();
  failures += check_learning_rate();
  failures += check_switched_off();
  failures += check_predictions();
  failures += check_refused_options();
  failures += check_wrong_shapes();
  failures += check_wrong_numbers();
  failures += check_refused_arguments();
  failures += check_list_and_end();
  failures += check_infinite_results();
  failures += check_infinite_states();
  failures += check_one_infinite_step();
  return failures;
}
