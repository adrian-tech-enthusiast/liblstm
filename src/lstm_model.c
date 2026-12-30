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
 * @file lstm_model.c
 * @brief The model that most programs use: a cell that learns from many sequences at once, and
 *   predicts. One update is one step of gradient descent, against the gradient of the mean of all
 *   losses.
 */

#include <allocator.h>
#include <num.h>
#include "lstm_cell.h"
#include "lstm_cell_backward.h"
#include "lstm_cell_parameters.h"
#include "lstm_log.h"
#include "lstm_model.h"
#include "lstm_sequence.h"
#include "lstm_update.h"

/**
 * Give the options that a model's cell has.
 *
 * @param const struct lstm_model_options *options
 *   The options of the model.
 *
 * @return struct lstm_cell_options
 *   All of them but the gradient limit.
 */
static struct lstm_cell_options get_cell_options(const struct lstm_model_options *options) {
  struct lstm_cell_options cell_options = {
    .input_size = options->input_size,
    .states_size = options->states_size,
    .output_size = options->output_size,
    .output = options->output,
    .learning_rate = options->learning_rate,
  };
  return cell_options;
}

/** {@inheritdoc} */
int lstm_internal_model_check_options(const struct lstm_model_options *options) {
  if (options == NULL) {
    return lstm_internal_refuse("A new model needs its options.");
  }
  if (!num_is_finite_non_negative(options->gradient_limit)) {
    return lstm_internal_refuse("A model's gradient limit must be a finite number that isn't negative.");
  }

  // The cell has the rules for all others.
  const struct lstm_cell_options cell_options = get_cell_options(options);
  return lstm_internal_cell_check_options(&cell_options);
}

/** {@inheritdoc} */
struct lstm_model* lstm_internal_model_create_zeros(const struct lstm_model_options *options) {
  if (lstm_internal_model_check_options(options) != 0) {
    return NULL;
  }
  struct lstm_model *model = allocator_allocate(1, sizeof(*model));
  if (model == NULL) {
    lstm_internal_log_refusal("There is no memory for a model.");
    return NULL;
  }
  const struct lstm_cell_options cell_options = get_cell_options(options);
  model->cell = lstm_internal_cell_create_zeros(&cell_options);
  if (model->cell == NULL) {
    allocator_free(model);
    return NULL;
  }
  model->gradient_limit = options->gradient_limit;
  return model;
}

/** {@inheritdoc} */
struct lstm_model* lstm_model_create(const struct lstm_model_options *options, vector_uniform_function uniform, void *state) {
  if (uniform == NULL) {
    lstm_internal_log_refusal("A new model needs a generator for its weights.");
    return NULL;
  }
  struct lstm_model *model = lstm_internal_model_create_zeros(options);
  if (model == NULL) {
    return NULL;
  }
  if (lstm_internal_parameters_draw(model->cell->params, uniform, state) != 0) {
    lstm_model_destroy(model);
    return NULL;
  }
  return model;
}

/** {@inheritdoc} */
struct lstm_model_options lstm_model_get_options(const struct lstm_model *model) {
  struct lstm_model_options options = {.input_size = 0};
  if (model == NULL) {
    lstm_internal_log_refusal("There is no model that has options.");
    return options;
  }
  const struct lstm_cell *cell = model->cell;
  options.input_size = cell->input_size;
  options.states_size = cell->states_size;
  options.output_size = cell->output_size;
  options.output = cell->output_kind;
  options.learning_rate = cell->learning_rate;
  options.gradient_limit = model->gradient_limit;
  return options;
}

/** {@inheritdoc} */
int lstm_model_set_learning_rate(struct lstm_model *model, double learning_rate) {
  if (model == NULL) {
    return lstm_internal_refuse("There is no model whose learning rate could change.");
  }
  if (!num_is_finite_non_negative(learning_rate)) {
    return lstm_internal_refuse(LSTM_LEARNING_RATE_REASON);
  }
  model->cell->learning_rate = learning_rate;
  return 0;
}

/** {@inheritdoc} */
void lstm_model_destroy(struct lstm_model *model) {
  if (model == NULL) {
    return;
  }
  lstm_cell_destroy(model->cell);
  allocator_free(model);
}

/**
 * Check every sequence of an update before the first one runs, and make room for the longest.
 *
 * @param struct lstm_cell *cell
 *   The model's cell.
 * @param const struct lstm_batch *batch
 *   The sequences.
 *
 * @return int
 *   0 when the cell can learn from them; otherwise 1, and the reason is logged.
 */
static int prepare_batch(struct lstm_cell *cell, const struct lstm_batch *batch) {
  if (lstm_internal_batch_check_lists(batch) != 0) {
    return 1;
  }
  for (size_t i = 0; i < batch->count; i++) {
    if (lstm_internal_sequence_check_input(cell, batch->inputs[i]) != 0) {
      return 1;
    }
    if (lstm_internal_sequence_check_expected(cell, batch->expected[i], batch->inputs[i]->rows) != 0) {
      return 1;
    }
  }
  int most_steps = lstm_internal_sequence_find_most_rows(batch->inputs, batch->count);
  return lstm_internal_cell_reserve_steps(cell, most_steps);
}

/**
 * Compare the sequence that ran last with its expected output, and add its gradient to the cell's.
 *
 * @param struct lstm_cell *cell
 *   The model's cell.
 * @param const struct matrix *expected
 *   The expected output. Its rows belong to the last steps.
 * @param double share
 *   The sequence's share of the update: 1 divided by the number of sequences.
 *
 * @return double
 *   The sequence's loss, the mean over its expected outputs.
 */
static double add_sequence(struct lstm_cell *cell, const struct matrix *expected, double share) {
  int first_answer = cell->step_count - expected->rows;
  double loss_sum = 0.0;
  for (int step = 0; step < cell->step_count; step++) {
    const double *answer = (step < first_answer) ? NULL : lstm_internal_sequence_row(expected, step - first_answer);
    loss_sum += lstm_internal_cell_compare_step(cell, step, answer);
  }
  lstm_internal_cell_add_gradients(cell, share / expected->rows);
  return loss_sum / expected->rows;
}

/**
 * Run every sequence of an update, and compute the mean of their losses with its gradient.
 *
 * @param struct lstm_cell *cell
 *   The model's cell, with room for the longest sequence. Its gradients are written.
 * @param const struct lstm_batch *batch
 *   The sequences, which are checked.
 * @param double *loss_out
 *   Where the mean loss is written, on success only.
 *
 * @return int
 *   0 on success; otherwise 1, when an output isn't a finite number, and the reason is logged.
 */
static int learn_batch(struct lstm_cell *cell, const struct lstm_batch *batch, double *loss_out) {
  double share = 1.0 / (double)batch->count;
  double loss_sum = 0.0;
  lstm_internal_parameters_clear(cell->gradients);
  for (size_t i = 0; i < batch->count; i++) {
    if (lstm_internal_sequence_run(cell, batch->inputs[i]) != 0) {
      return 1;
    }
    loss_sum += add_sequence(cell, batch->expected[i], share);
  }
  *loss_out = loss_sum * share;
  return 0;
}

/** {@inheritdoc} */
int lstm_model_train(struct lstm_model *model, struct matrix *const *inputs, struct matrix *const *expected, size_t sequence_count, double *loss_out) {
  if (model == NULL) {
    return lstm_internal_refuse("There is no model to train.");
  }
  struct lstm_cell *cell = model->cell;
  struct lstm_batch batch = {.inputs = inputs, .expected = expected, .count = sequence_count};
  struct lstm_update update = {.cells = &cell, .cell_count = 1, .gradient_limit = model->gradient_limit, .loss = 0.0};
  if (prepare_batch(cell, &batch) != 0 || learn_batch(cell, &batch, &update.loss) != 0) {
    return 1;
  }
  return lstm_internal_update_run(&update, loss_out);
}

/** {@inheritdoc} */
struct matrix* lstm_model_predict(struct lstm_model *model, const struct matrix *input) {
  if (model == NULL) {
    lstm_internal_log_refusal("There is no model to predict with.");
    return NULL;
  }
  struct lstm_cell *cell = model->cell;
  if (lstm_internal_sequence_check_input(cell, input) != 0) {
    return NULL;
  }
  if (lstm_internal_cell_reserve_steps(cell, input->rows) != 0 || lstm_internal_sequence_run(cell, input) != 0) {
    return NULL;
  }
  struct matrix *output = matrix_create(input->rows, cell->output_size);
  if (output == NULL) {
    lstm_internal_log_refusal(LSTM_PREDICTION_MEMORY_REASON);
    return NULL;
  }
  for (int step = 0; step < output->rows; step++) {
    lstm_internal_sequence_write_row(output, step, cell->steps[step]->output);
  }
  return output;
}
