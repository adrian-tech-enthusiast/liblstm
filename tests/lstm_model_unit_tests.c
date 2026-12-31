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
 * @file lstm_model_unit_tests.c
 * @brief The tests of the model: its update, its limit, its predictions, and what it refuses.
 */

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <prng.h>
#include <test.h>
#include "../include/lstm.h"
#include "../src/lstm_cell_parameters.h"
#include "../src/lstm_model.h"
#include "lstm_model_unit_tests.h"
#include "test_log.h"
#include "test_sequence.h"

/**
 * Room for the name of a check.
 */
#define NAME_SIZE 128

/**
 * The sizes of the models here.
 */
#define INPUT_SIZE 2
#define STATES_SIZE 3
#define OUTPUT_SIZE 2

/**
 * How many weights and biases such a model has: 4 gates of 3 rows with 5 weights and a bias, and 2
 * outputs with 3 weights and a bias.
 */
#define WEIGHT_COUNT 80

/**
 * How many sequences an update has here.
 */
#define SEQUENCE_COUNT 3

/**
 * The seed of the first weights.
 */
#define WEIGHT_SEED 31

/**
 * How far a result may be from the one worked out here. Both add up the same numbers, in another
 * order.
 */
#define TOLERANCE 1e-14

/**
 * What loss_out holds before a training that is refused.
 */
#define UNTOUCHED_LOSS 123.0

/**
 * The sequences of one update, as vectors for a cell and as matrices for a model.
 */
struct model_batch {

  /**
   * The sequences for a cell.
   *
   * @var struct test_sequence *sequences[SEQUENCE_COUNT].
   */
  struct test_sequence *sequences[SEQUENCE_COUNT];

  /**
   * The same inputs for a model.
   *
   * @var struct matrix *inputs[SEQUENCE_COUNT].
   */
  struct matrix *inputs[SEQUENCE_COUNT];

  /**
   * The same expected outputs for a model.
   *
   * @var struct matrix *expected[SEQUENCE_COUNT].
   */
  struct matrix *expected[SEQUENCE_COUNT];
};

/**
 * A kind of output with a gradient limit.
 */
struct update_case {

  /**
   * What the case is, for the pass or fail line.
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
   * The gradient limit.
   *
   * @var double gradient_limit.
   */
  double gradient_limit;

  /**
   * 1 when the gradient is longer than the limit; otherwise 0.
   *
   * @var int is_limited.
   */
  int is_limited;
};

/**
 * What an update must give, worked out from cells.
 */
struct expected_update {

  /**
   * The mean loss of the sequences.
   *
   * @var double loss.
   */
  double loss;

  /**
   * The length of the mean gradient.
   *
   * @var double length.
   */
  double length;

  /**
   * The weights and biases after the update.
   *
   * @var double weights[WEIGHT_COUNT].
   */
  double weights[WEIGHT_COUNT];
};

/**
 * Give the options that every test begins with.
 *
 * @return struct lstm_model_options
 *   The options.
 */
static struct lstm_model_options get_options(void) {
  struct lstm_model_options options = {.input_size = INPUT_SIZE, .states_size = STATES_SIZE, .output_size = OUTPUT_SIZE, .output = LSTM_OUTPUT_YES_NO, .learning_rate = 0.5, .gradient_limit = 0.0};
  return options;
}

/**
 * Create a model whose first weights come from WEIGHT_SEED.
 *
 * @param const struct lstm_model_options *options
 *   Its options.
 *
 * @return struct lstm_model*
 *   The model; otherwise NULL.
 */
static struct lstm_model* create_model(const struct lstm_model_options *options) {
  struct prng *prng = prng_create(WEIGHT_SEED);
  if (prng == NULL) {
    return NULL;
  }
  struct lstm_model *model = lstm_model_create(options, test_uniform, prng);
  prng_destroy(prng);
  return model;
}

/**
 * Create a cell with the weights of create_model(), whose trainings change nothing.
 *
 * @param enum lstm_output output
 *   The kind of output.
 *
 * @return struct lstm_cell*
 *   The cell; otherwise NULL.
 */
static struct lstm_cell* create_cell(enum lstm_output output) {
  struct prng *prng = prng_create(WEIGHT_SEED);
  if (prng == NULL) {
    return NULL;
  }
  const struct lstm_cell_options options = {.input_size = INPUT_SIZE, .states_size = STATES_SIZE, .output_size = OUTPUT_SIZE, .output = output, .learning_rate = 0.0};
  struct lstm_cell *cell = lstm_cell_create(&options, test_uniform, prng);
  prng_destroy(prng);
  return cell;
}

/**
 * Copy all weights and biases into a list.
 *
 * @param const struct lstm_cell_trainable_params *params
 *   The weights and biases, or a gradient.
 * @param double *list
 *   Where they are written, WEIGHT_COUNT numbers.
 */
static void copy_params(const struct lstm_cell_trainable_params *params, double *list) {
  size_t position = 0;
  for (int index = 0; index < LSTM_LIST_COUNT; index++) {
    struct lstm_number_list block = lstm_internal_parameters_list(params, index);
    for (size_t i = 0; i < block.count && position < WEIGHT_COUNT; i++) {
      list[position] = block.values[i];
      position++;
    }
  }
}

/**
 * Free the sequences of an update.
 *
 * @param struct model_batch *batch
 *   The sequences.
 */
static void free_batch(struct model_batch *batch) {
  for (int i = 0; i < SEQUENCE_COUNT; i++) {
    test_sequence_destroy(batch->sequences[i]);
    matrix_destroy(batch->inputs[i]);
    matrix_destroy(batch->expected[i]);
  }
}

/**
 * Create the sequences of an update: 3 steps with an answer at the last one, 7 steps with answers
 * at the last four, and 5 steps with an answer at each.
 *
 * @param const struct lstm_cell *cell
 *   A cell that they fit.
 * @param struct model_batch *batch
 *   Where they are written.
 *
 * @return int
 *   0 on success; otherwise 1. free_batch() frees them in both cases.
 */
static int create_batch(const struct lstm_cell *cell, struct model_batch *batch) {
  static const int step_counts[SEQUENCE_COUNT] = {3, 7, 5};
  static const int first_answers[SEQUENCE_COUNT] = {2, 3, 0};
  struct prng *prng = prng_create(77);
  int missing_count = (prng == NULL) ? 1 : 0;
  for (int i = 0; i < SEQUENCE_COUNT; i++) {
    struct test_sequence *sequence = (missing_count == 0) ? test_sequence_create(cell, step_counts[i], first_answers[i], prng) : NULL;
    batch->sequences[i] = sequence;
    batch->inputs[i] = (sequence == NULL) ? NULL : test_matrix_from_vectors(sequence->inputs, 0, step_counts[i]);
    batch->expected[i] = (sequence == NULL) ? NULL : test_matrix_from_vectors(sequence->outputs, first_answers[i], step_counts[i]);
    missing_count += (batch->inputs[i] == NULL || batch->expected[i] == NULL) ? 1 : 0;
  }
  prng_destroy(prng);
  return (missing_count == 0) ? 0 : 1;
}

/**
 * Work out an update from what a cell says about each sequence alone.
 *
 * @param struct lstm_cell *cell
 *   A cell with the model's weights and a learning rate of 0.
 * @param const struct model_batch *batch
 *   The sequences.
 * @param const struct lstm_model_options *options
 *   The model's options.
 * @param struct expected_update *update
 *   Where it is written.
 *
 * @return int
 *   0 on success; otherwise 1.
 */
static int work_out_update(struct lstm_cell *cell, const struct model_batch *batch, const struct lstm_model_options *options, struct expected_update *update) {
  double mean_gradient[WEIGHT_COUNT] = {0.0};
  update->loss = 0.0;
  for (int i = 0; i < SEQUENCE_COUNT; i++) {
    const struct test_sequence *sequence = batch->sequences[i];
    struct lstm_cell_training_result *result = lstm_cell_train(cell, sequence->inputs, sequence->outputs, sequence->step_count);
    if (result == NULL) {
      return 1;
    }
    update->loss += result->loss / SEQUENCE_COUNT;
    lstm_cell_training_result_destroy(result);
    double gradient[WEIGHT_COUNT];
    copy_params(cell->gradients, gradient);
    for (int j = 0; j < WEIGHT_COUNT; j++) {
      mean_gradient[j] += gradient[j] / SEQUENCE_COUNT;
    }
  }

  // Its length, and the step against it.
  double square_sum = 0.0;
  for (int j = 0; j < WEIGHT_COUNT; j++) {
    square_sum += mean_gradient[j] * mean_gradient[j];
  }
  update->length = sqrt(square_sum);
  int is_limited = options->gradient_limit > 0.0 && update->length > options->gradient_limit;
  double factor = (is_limited != 0) ? options->gradient_limit / update->length : 1.0;
  copy_params(cell->params, update->weights);
  for (int j = 0; j < WEIGHT_COUNT; j++) {
    update->weights[j] -= options->learning_rate * factor * mean_gradient[j];
  }
  return 0;
}

/**
 * Check one update against the one that is worked out here.
 *
 * @param const struct update_case *test
 *   The case.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_update(const struct update_case *test) {
  struct lstm_model_options options = get_options();
  options.output = test->output;
  options.gradient_limit = test->gradient_limit;
  struct lstm_model *model = create_model(&options);
  struct lstm_cell *cell = create_cell(test->output);
  if (model == NULL || cell == NULL) {
    lstm_model_destroy(model);
    lstm_cell_destroy(cell);
    return unit_test_report(test->name, 0, "the model and the cell can be created");
  }
  struct model_batch batch;
  struct expected_update update = {.loss = 0.0, .length = 0.0};
  int status = create_batch(cell, &batch);
  double loss = UNTOUCHED_LOSS;
  double weights[WEIGHT_COUNT] = {0.0};
  if (status == 0) {
    status = work_out_update(cell, &batch, &options, &update);
    status += lstm_model_train(model, batch.inputs, batch.expected, SEQUENCE_COUNT, &loss);
    copy_params(model->cell->params, weights);
  }

  // The case is what its name says, and the update is right.
  int is_limited = test->gradient_limit > 0.0 && update.length > test->gradient_limit;
  int failures = unit_test_report("one update", status == 0 && is_limited == test->is_limited, test->name);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "%s: its loss", test->name);
  failures += unit_test_value(name, loss, update.loss, TOLERANCE);
  (void)snprintf(name, sizeof(name), "%s: its new weights", test->name);
  failures += unit_test_array(name, weights, update.weights, WEIGHT_COUNT, TOLERANCE);
  free_batch(&batch);
  lstm_cell_destroy(cell);
  lstm_model_destroy(model);
  return failures;
}

/**
 * Check the updates with and without a limit.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_updates(void) {
  static const struct update_case cases[] = {
    {"numbers without a limit", LSTM_OUTPUT_NUMBER, 0.0, 0},
    {"numbers over the limit", LSTM_OUTPUT_NUMBER, 0.05, 1},
    {"yes or no within the limit", LSTM_OUTPUT_YES_NO, 100.0, 0},
    {"yes or no over the limit", LSTM_OUTPUT_YES_NO, 0.01, 1},
    {"classes without a limit", LSTM_OUTPUT_CLASS, 0.0, 0},
    {"classes over the limit", LSTM_OUTPUT_CLASS, 0.02, 1},
  };
  int failures = 0;
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    failures += check_update(&cases[i]);
  }
  return failures;
}

/**
 * Check that the limit also holds for a gradient whose square is too large for a double, and that a
 * gradient of zeros stays one.
 *
 * With every weight 0 but the output's, which is 1, each gate is open by half and the output is 0.
 * The expected output is 1, so the loss is 1 and its gradient by the output is -2. By the
 * candidate's weight, it is -2 * 0.5 * 0.5 * x, and with x = 1e200 nothing else counts. So the
 * limit of 1 leaves -1 for this weight, and the learning rate of 0.5 makes it 0.5.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_extreme_gradients(void) {
  const struct lstm_model_options options = {.input_size = 1, .states_size = 1, .output_size = 1, .output = LSTM_OUTPUT_NUMBER, .learning_rate = 0.5, .gradient_limit = 1.0};
  struct lstm_model *model = create_model(&options);
  struct matrix *input = matrix_create(1, 1);
  struct matrix *expected = matrix_create(1, 1);
  if (model == NULL || input == NULL || expected == NULL) {
    lstm_model_destroy(model);
    matrix_destroy(input);
    matrix_destroy(expected);
    return unit_test_report("an extreme gradient", 0, "the model can be created");
  }
  struct lstm_cell_trainable_params *params = model->cell->params;
  lstm_internal_parameters_clear(params);
  params->layers[LSTM_CELL_OUTPUT].weights->items[0] = 1.0;
  input->items[0] = 1e200;

  // First the right answer: no loss, and no gradient.
  double loss = UNTOUCHED_LOSS;
  int status = lstm_model_train(model, &input, &expected, 1, &loss);
  int failures = unit_test_report("a gradient of zeros", status == 0 && loss == 0.0 && params->layers[LSTM_CANDIDATE].weights->items[0] == 0.0, "it changes nothing");

  // Then the wrong one. The bias of the output has a gradient of 2, which is nothing beside the
  // other.
  expected->items[0] = 1.0;
  status = lstm_model_train(model, &input, &expected, 1, &loss);
  failures += unit_test_report("a gradient of 5e199", status == 0 && loss == 1.0, "the training works");
  failures += unit_test_value("a gradient of 5e199: the candidate's weight", params->layers[LSTM_CANDIDATE].weights->items[0], 0.5, TOLERANCE);
  failures += unit_test_value("a gradient of 5e199: the output's bias", params->layers[LSTM_CELL_OUTPUT].bias->items[0], 0.0, TOLERANCE);
  matrix_destroy(input);
  matrix_destroy(expected);
  lstm_model_destroy(model);
  return failures;
}

/**
 * Check that a gradient that isn't finite is refused as such, and not as a learning rate that is
 * too high.
 *
 * @param double learning_rate
 *   The learning rate, which may be 0.
 * @param double gradient_limit
 *   The gradient limit.
 * @param const char *name
 *   What the case is.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_infinite_gradient(double learning_rate, double gradient_limit, const char *name) {
  const struct lstm_model_options options = {.input_size = 1, .states_size = 1, .output_size = 1, .output = LSTM_OUTPUT_NUMBER, .learning_rate = learning_rate, .gradient_limit = gradient_limit};
  struct lstm_model *model = create_model(&options);
  struct matrix *input = matrix_create(1, 1);
  struct matrix *expected = matrix_create(1, 1);
  if (model == NULL || input == NULL || expected == NULL) {
    lstm_model_destroy(model);
    matrix_destroy(input);
    matrix_destroy(expected);
    return unit_test_report(name, 0, "the model can be created");
  }

  // The loss is 1e20. The gradient of the candidate's weight would be a quarter of 2e10 * 1e300.
  const struct lstm_cell_trainable_params *params = model->cell->params;
  lstm_internal_parameters_clear(params);
  params->layers[LSTM_CELL_OUTPUT].weights->items[0] = 1.0;
  input->items[0] = 1e300;
  expected->items[0] = 1e10;
  double loss = UNTOUCHED_LOSS;
  int status = lstm_model_train(model, &input, &expected, 1, &loss);
  int failures = test_log_expect(name, status, "The gradient isn't finite");
  int is_same = params->layers[LSTM_CELL_OUTPUT].bias->items[0] == 0.0 && params->layers[LSTM_CELL_OUTPUT].weights->items[0] == 1.0;
  failures += unit_test_report(name, is_same != 0 && loss == UNTOUCHED_LOSS, "the weights and the loss are as they were");
  matrix_destroy(input);
  matrix_destroy(expected);
  lstm_model_destroy(model);
  return failures;
}

/**
 * Check the options that a model shows, and a learning rate that changes between two updates.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_learning_rate(void) {
  struct lstm_model_options options = get_options();
  options.gradient_limit = 0.25;
  struct lstm_model *model = create_model(&options);
  int is_same = test_model_has_options(model, &options);
  int failures = unit_test_report("the options of a new model", is_same, "they are those that it was created with");

  // Two models that differ in nothing but the way to their learning rate.
  options.learning_rate = 0.125;
  struct lstm_model *other = create_model(&options);
  struct lstm_cell *cell = create_cell(options.output);
  struct model_batch batch;
  if (model == NULL || other == NULL || cell == NULL) {
    lstm_model_destroy(model);
    lstm_model_destroy(other);
    lstm_cell_destroy(cell);
    return failures + unit_test_report("a changed learning rate", 0, "the models can be created");
  }
  int status = create_batch(cell, &batch);
  status += lstm_model_set_learning_rate(model, 0.125);
  is_same = test_model_has_options(model, &options);
  failures += unit_test_report("a changed learning rate", status == 0 && is_same != 0, "the other options stay");
  status += lstm_model_train(model, batch.inputs, batch.expected, SEQUENCE_COUNT, NULL);
  status += lstm_model_train(other, batch.inputs, batch.expected, SEQUENCE_COUNT, NULL);
  is_same = test_params_are_same(model->cell->params, other->cell->params);
  int has_moved = !test_params_are_same(model->cell->params, cell->params);
  failures += unit_test_report("a changed learning rate", status == 0 && is_same != 0 && has_moved != 0, "the next update uses it");

  // What a new model refuses is refused here too.
  static const double wrong_rates[] = {-0.5, NAN, INFINITY};
  static const char *const names[] = {"a change to a negative learning rate", "to a learning rate that isn't a number", "to an infinite learning rate"};
  for (size_t i = 0; i < sizeof(wrong_rates) / sizeof(wrong_rates[0]); i++) {
    status = lstm_model_set_learning_rate(model, wrong_rates[i]);
    failures += test_log_expect(names[i], status, "A cell's learning rate must be a finite number");
  }
  is_same = test_model_has_options(model, &options);
  failures += unit_test_report("the refused learning rates", is_same, "the model keeps its own");
  options.learning_rate = 0.0;
  status = lstm_model_set_learning_rate(model, 0.0);
  is_same = test_model_has_options(model, &options);
  failures += unit_test_report("a learning rate of 0", status == 0 && is_same != 0, "it is allowed");

  // Without a model.
  status = lstm_model_set_learning_rate(NULL, 0.5);
  failures += test_log_expect("a learning rate without a model", status, "There is no model whose learning rate could change");
  const struct lstm_model_options none = lstm_model_get_options(NULL);
  int is_zero = none.input_size == 0 && none.states_size == 0 && none.output_size == 0;
  failures += test_log_expect("the options without a model", is_zero, "There is no model that has options");
  free_batch(&batch);
  lstm_cell_destroy(cell);
  lstm_model_destroy(other);
  lstm_model_destroy(model);
  return failures;
}

/**
 * Check that a prediction is what the cell gives, twice, and that it leaves the weights as they
 * are.
 *
 * @param enum lstm_output output
 *   The kind of output.
 * @param const char *name
 *   Its name.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_prediction(enum lstm_output output, const char *name) {
  struct lstm_model_options options = get_options();
  options.output = output;
  struct lstm_model *model = create_model(&options);
  struct lstm_cell *cell = create_cell(output);
  if (model == NULL || cell == NULL) {
    lstm_model_destroy(model);
    lstm_cell_destroy(cell);
    return unit_test_report(name, 0, "the model and the cell can be created");
  }
  struct model_batch batch;
  int status = create_batch(cell, &batch);
  int failures = 0;

  // Two rounds, so that each sequence comes after a longer one and after a shorter one.
  for (int round = 0; round < 2 * SEQUENCE_COUNT && status == 0; round++) {
    const struct test_sequence *sequence = batch.sequences[round % SEQUENCE_COUNT];
    status = lstm_cell_forward(cell, sequence->inputs, sequence->step_count);
    struct matrix *prediction = lstm_model_predict(model, batch.inputs[round % SEQUENCE_COUNT]);
    if (status != 0 || prediction == NULL || prediction->rows != sequence->step_count) {
      failures += unit_test_report(name, 0, "it predicts a row for each step");
      matrix_destroy(prediction);
      break;
    }
    for (int step = 0; step < prediction->rows; step++) {
      char step_name[NAME_SIZE];
      (void)snprintf(step_name, sizeof(step_name), "%s: round %d, step %d", name, round + 1, step + 1);
      failures += unit_test_identical(step_name, &prediction->items[(size_t)step * OUTPUT_SIZE], cell->steps[step]->output->items, OUTPUT_SIZE);
    }
    matrix_destroy(prediction);
  }
  int is_same = test_params_are_same(model->cell->params, cell->params);
  failures += unit_test_report(name, status == 0 && is_same != 0, "the predictions leave the weights as they are");
  free_batch(&batch);
  lstm_cell_destroy(cell);
  lstm_model_destroy(model);
  return failures;
}

/**
 * Check that options are refused with their reason.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_refused_options(void) {
  const char *const sizes_reason = "A cell's sizes must be at least 1";
  const char *const rate_reason = "A cell's learning rate must be a finite number";
  const char *const limit_reason = "A model's gradient limit must be a finite number";
  struct lstm_model_options cases[9];
  size_t case_count = sizeof(cases) / sizeof(cases[0]);
  for (size_t i = 0; i < case_count; i++) {
    cases[i] = get_options();
  }
  cases[0].input_size = 0;
  cases[1].states_size = 0;
  cases[2].output_size = -1;
  cases[3].learning_rate = -0.1;
  cases[4].learning_rate = (double)NAN;
  cases[5].gradient_limit = -1.0;
  cases[6].gradient_limit = (double)NAN;
  cases[7].gradient_limit = (double)INFINITY;
  cases[8].output = (enum lstm_output)3;
  const char *const names[] = {"a model without an input", "a model without states", "a model with a negative number of outputs", "a model with a negative learning rate", "a model with a learning rate that isn't a number", "a negative limit", "a limit that isn't a number", "an infinite limit", "a model with an unknown kind of output"};
  const char *const reasons[] = {sizes_reason, sizes_reason, sizes_reason, rate_reason, rate_reason, limit_reason, limit_reason, limit_reason, "The cell's kind of output isn't one of"};
  int failures = 0;
  for (size_t i = 0; i < case_count; i++) {
    struct lstm_model *model = create_model(&cases[i]);
    failures += test_log_expect(names[i], model == NULL, reasons[i]);
    lstm_model_destroy(model);
  }

  // The pointers.
  struct lstm_model *model = create_model(NULL);
  failures += test_log_expect("a model without options", model == NULL, "A new model needs its options");
  lstm_model_destroy(model);
  const struct lstm_model_options options = get_options();
  model = lstm_model_create(&options, NULL, NULL);
  failures += test_log_expect("a model without a generator", model == NULL, "A new model needs a generator");
  lstm_model_destroy(model);
  const double numbers[] = {0.5, 0.25, NAN};
  struct unit_test_planned_numbers wrong = {.numbers = numbers, .count = 3, .given_count = 0};
  model = lstm_model_create(&options, unit_test_next_number, &wrong);
  failures += test_log_expect("a model whose generator gives NaN", model == NULL && wrong.given_count == 3, "The generator for the first weights");
  lstm_model_destroy(model);
  return failures;
}

/**
 * A model, two sequences that it accepts, and a copy of its weights: what every refused training is
 * made from.
 */
struct refusal_scene {

  /**
   * The model.
   *
   * @var struct lstm_model *model.
   */
  struct lstm_model *model;

  /**
   * A cell with the same first weights.
   *
   * @var struct lstm_cell *untouched.
   */
  struct lstm_cell *untouched;

  /**
   * The sequences.
   *
   * @var struct model_batch batch.
   */
  struct model_batch batch;
};

/**
 * Check that a training is refused with its reason, and changes neither a weight nor the loss.
 *
 * @param struct refusal_scene *scene
 *   The scene. Its last sequence has what is refused.
 * @param const char *name
 *   What is refused.
 * @param const char *reason
 *   The words with which the message begins.
 *
 * @return int
 *   The number of failed checks.
 */
static int expect_refused_training(struct refusal_scene *scene, const char *name, const char *reason) {
  double loss = UNTOUCHED_LOSS;
  int status = lstm_model_train(scene->model, scene->batch.inputs, scene->batch.expected, SEQUENCE_COUNT, &loss);
  int failures = test_log_expect(name, status == 1, reason);
  int is_same = test_params_are_same(scene->model->cell->params, scene->untouched->params);
  failures += unit_test_report(name, is_same != 0 && loss == UNTOUCHED_LOSS, "the weights and the loss are as they were");
  return failures;
}

/**
 * Check a matrix in place of the last sequence's input or expected output.
 *
 * @param struct refusal_scene *scene
 *   The scene.
 * @param struct matrix **place
 *   Where the matrix goes: an element of the inputs or of the expected outputs.
 * @param struct matrix *matrix
 *   The matrix, or NULL.
 * @param const char *name
 *   What is refused.
 * @param const char *reason
 *   The words with which the message begins.
 *
 * @return int
 *   The number of failed checks.
 */
static int expect_refused_matrix(struct refusal_scene *scene, struct matrix **place, struct matrix *matrix, const char *name, const char *reason) {
  struct matrix *accepted = *place;
  *place = matrix;
  int failures = expect_refused_training(scene, name, reason);
  *place = accepted;
  return failures;
}

/**
 * Check a number in place of one that is accepted.
 *
 * @param struct refusal_scene *scene
 *   The scene.
 * @param double *place
 *   Where the number goes.
 * @param double value
 *   The number.
 * @param const char *name
 *   What is refused.
 * @param const char *reason
 *   The words with which the message begins.
 *
 * @return int
 *   The number of failed checks.
 */
static int expect_refused_number(struct refusal_scene *scene, double *place, double value, const char *name, const char *reason) {
  double accepted = *place;
  *place = value;
  int failures = expect_refused_training(scene, name, reason);
  *place = accepted;
  return failures;
}

/**
 * Check what a training refuses in its sequences. The last one of them is wrong each time, so the
 * ones before it must not have changed anything.
 *
 * @param struct refusal_scene *scene
 *   The scene.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_refused_sequences(struct refusal_scene *scene) {
  const char *const input_reason = "A sequence needs a matrix with input_size columns";
  const char *const columns_reason = "A sequence needs a matrix of expected outputs";
  const char *const rows_reason = "A sequence needs from one expected output";
  const char *const answer_reason = "An expected output of a sequence isn't finite";
  int last = SEQUENCE_COUNT - 1;
  struct matrix **input = &scene->batch.inputs[last];
  struct matrix **expected = &scene->batch.expected[last];

  // Matrices of a wrong shape. All their numbers are 0, which is a finite number and a sure no.
  double zeros[40] = {0.0};
  struct matrix no_rows = {.items = zeros, .rows = 0, .columns = INPUT_SIZE};
  struct matrix one_column = {.items = zeros, .rows = 5, .columns = 1};
  struct matrix three_columns = {.items = zeros, .rows = 5, .columns = 3};
  struct matrix six_rows = {.items = zeros, .rows = 6, .columns = OUTPUT_SIZE};
  struct matrix input_without_array = {.items = NULL, .rows = 5, .columns = INPUT_SIZE};
  struct matrix answer_without_array = {.items = NULL, .rows = 5, .columns = OUTPUT_SIZE};
  int failures = expect_refused_matrix(scene, input, NULL, "a missing input", input_reason);
  failures += expect_refused_matrix(scene, input, &no_rows, "an input without a step", input_reason);
  failures += expect_refused_matrix(scene, input, &one_column, "an input with too few columns", input_reason);
  failures += expect_refused_matrix(scene, input, &three_columns, "an input with too many columns", input_reason);
  failures += expect_refused_matrix(scene, input, &input_without_array, "an input without its array", input_reason);
  failures += expect_refused_matrix(scene, expected, NULL, "a missing expected output", columns_reason);
  failures += expect_refused_matrix(scene, expected, &one_column, "an expected output with too few columns", columns_reason);
  failures += expect_refused_matrix(scene, expected, &three_columns, "an expected output with too many columns", columns_reason);
  failures += expect_refused_matrix(scene, expected, &no_rows, "no expected output", rows_reason);
  failures += expect_refused_matrix(scene, expected, &six_rows, "more expected outputs than steps", rows_reason);
  failures += expect_refused_matrix(scene, expected, &answer_without_array, "an expected output without its array", "An expected output of a sequence has no array");

  // Numbers in the last place of each.
  double *last_input = &(*input)->items[((*input)->rows * INPUT_SIZE) - 1];
  double *last_answer = &(*expected)->items[((*expected)->rows * OUTPUT_SIZE) - 1];
  failures += expect_refused_number(scene, last_input, (double)NAN, "an input that isn't a number", "An input of a sequence isn't a finite number");
  failures += expect_refused_number(scene, last_input, (double)INFINITY, "an infinite input", "An input of a sequence isn't a finite number");
  failures += expect_refused_number(scene, last_answer, (double)NAN, "an expected output that isn't a number", answer_reason);
  failures += expect_refused_number(scene, last_answer, 1.5, "an expected yes of 1.5", answer_reason);
  return failures;
}

/**
 * Check what a training refuses in its arguments, and that it needs no place for the loss.
 *
 * @param struct refusal_scene *scene
 *   The scene. Its model is trained once here, at the end.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_refused_arguments(struct refusal_scene *scene) {
  const char *const reason = "A training needs at least one sequence";
  struct matrix *const *inputs = scene->batch.inputs;
  struct matrix *const *expected = scene->batch.expected;
  int status = lstm_model_train(NULL, inputs, expected, SEQUENCE_COUNT, NULL);
  int failures = test_log_expect("a training without a model", status == 1, "There is no model to train");
  status = lstm_model_train(scene->model, NULL, expected, SEQUENCE_COUNT, NULL);
  failures += test_log_expect("a training without inputs", status == 1, reason);
  status = lstm_model_train(scene->model, inputs, NULL, SEQUENCE_COUNT, NULL);
  failures += test_log_expect("a training without expected outputs", status == 1, reason);
  status = lstm_model_train(scene->model, inputs, expected, 0, NULL);
  failures += test_log_expect("a training without a sequence", status == 1, reason);

  // The predictions.
  const struct matrix *prediction = lstm_model_predict(NULL, inputs[0]);
  failures += test_log_expect("a prediction without a model", prediction == NULL, "There is no model to predict with");
  prediction = lstm_model_predict(scene->model, NULL);
  failures += test_log_expect("a prediction without an input", prediction == NULL, "A sequence needs a matrix with input_size columns");
  const struct matrix without_array = {.items = NULL, .rows = 9, .columns = INPUT_SIZE};
  prediction = lstm_model_predict(scene->model, &without_array);
  failures += test_log_expect("a prediction with an input without its array", prediction == NULL, "A sequence needs a matrix with input_size columns");

  // None of them changed the model. Without a place for the loss, the training works.
  int is_same = test_params_are_same(scene->model->cell->params, scene->untouched->params);
  failures += unit_test_report("refused arguments", is_same != 0, "the weights are as they were");
  status = lstm_model_train(scene->model, inputs, expected, SEQUENCE_COUNT, NULL);
  is_same = test_params_are_same(scene->model->cell->params, scene->untouched->params);
  failures += unit_test_report("a training without a place for the loss", status == 0 && is_same == 0, "it changes the weights");
  return failures;
}

/**
 * Check that a model survives a calculation that gives no finite number.
 *
 * @param struct refusal_scene *scene
 *   The scene, whose outputs are numbers. Its weights are changed and set back here.
 *
 * @return int
 *   The number of failed checks.
 */
static int check_infinite_results(struct refusal_scene *scene) {
  struct lstm_cell *cell = scene->model->cell;

  // An output of 1e200: its squared error is too large for a double.
  cell->params->layers[LSTM_CELL_OUTPUT].bias->items[0] = 1e200;
  scene->untouched->params->layers[LSTM_CELL_OUTPUT].bias->items[0] = 1e200;
  int failures = expect_refused_training(scene, "an infinite loss", "The loss of a training isn't a finite number");

  // An output that is infinite itself.
  cell->params->layers[LSTM_CELL_OUTPUT].bias->items[0] = (double)INFINITY;
  scene->untouched->params->layers[LSTM_CELL_OUTPUT].bias->items[0] = (double)INFINITY;
  failures += expect_refused_training(scene, "an infinite output", "The output of a step isn't a finite number");
  const struct matrix *prediction = lstm_model_predict(scene->model, scene->batch.inputs[0]);
  failures += test_log_expect("the prediction of an infinite output", prediction == NULL, "The output of a step isn't a finite number");

  // An error of about 1e10, and the largest learning rate: the new weights would be infinite.
  cell->params->layers[LSTM_CELL_OUTPUT].bias->items[0] = 1e10;
  scene->untouched->params->layers[LSTM_CELL_OUTPUT].bias->items[0] = 1e10;
  cell->learning_rate = DBL_MAX;
  failures += expect_refused_training(scene, "an infinite weight", "An update would make a weight that isn't a finite number");
  return failures;
}

/**
 * Run a group of refusals with a scene of its own.
 *
 * @param enum lstm_output output
 *   The kind of output.
 * @param int (*check)(struct refusal_scene *scene)
 *   The checks.
 *
 * @return int
 *   The number of failed checks.
 */
static int run_with_scene(enum lstm_output output, int (*check)(struct refusal_scene *scene)) {
  struct lstm_model_options options = get_options();
  options.output = output;
  struct refusal_scene scene = {.model = create_model(&options), .untouched = create_cell(output)};
  if (scene.model == NULL || scene.untouched == NULL) {
    lstm_model_destroy(scene.model);
    lstm_cell_destroy(scene.untouched);
    return unit_test_report("what a model refuses", 0, "the model can be created");
  }
  int status = create_batch(scene.untouched, &scene.batch);
  int failures = (status == 0) ? check(&scene) : unit_test_report("what a model refuses", 0, "the sequences can be created");
  free_batch(&scene.batch);
  lstm_cell_destroy(scene.untouched);
  lstm_model_destroy(scene.model);
  return failures;
}

/** {@inheritdoc} */
int run_lstm_model_unit_tests(void) {
  if (test_log_start() != 0) {
    (void)unit_test_report("the model", 0, "the messages can be kept");
    return EXIT_FAILURE;
  }
  int failures = check_updates();
  failures += check_extreme_gradients();
  failures += check_prediction(LSTM_OUTPUT_NUMBER, "the prediction of numbers");
  failures += check_prediction(LSTM_OUTPUT_YES_NO, "the prediction of a yes or no");
  failures += check_prediction(LSTM_OUTPUT_CLASS, "the prediction of classes");
  failures += check_infinite_gradient(0.5, 1.0, "a gradient of a model that is too large");
  failures += check_infinite_gradient(0.0, 0.0, "the same with a learning rate of 0");
  failures += check_learning_rate();
  failures += check_refused_options();
  failures += run_with_scene(LSTM_OUTPUT_YES_NO, check_refused_sequences);
  failures += run_with_scene(LSTM_OUTPUT_YES_NO, check_refused_arguments);
  failures += run_with_scene(LSTM_OUTPUT_NUMBER, check_infinite_results);
  test_log_stop();
  return (failures == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
