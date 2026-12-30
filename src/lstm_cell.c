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
 * @file lstm_cell.c
 * @brief The life of a cell: what it may be, its parts, and its room for the steps of a sequence. A
 *   program creates a cell here, and so does each model.
 */

#include <limits.h>
#include <allocator.h>
#include <num.h>
#include "lstm_cell.h"
#include "lstm_cell_parameters.h"
#include "lstm_cell_step.h"
#include "lstm_cell_workspace.h"
#include "lstm_log.h"
#include "lstm_output.h"

/** {@inheritdoc} */
int lstm_internal_cell_is_missing(const struct lstm_cell *cell) {
  // Every cell of the library has its weights.
  return cell == NULL || cell->params == NULL;
}

/**
 * Tell whether a cell can have the sizes of its options.
 *
 * @param const struct lstm_cell_options *options
 *   The options.
 *
 * @return int
 *   1 when each is at least 1, and a gate's columns, input_size + states_size, fit into an int;
 *   otherwise 0.
 */
static int are_sizes_allowed(const struct lstm_cell_options *options) {
  if (options->input_size < 1 || options->states_size < 1 || options->output_size < 1) {
    return 0;
  }
  return (options->input_size <= INT_MAX - options->states_size) ? 1 : 0;
}

/** {@inheritdoc} */
int lstm_internal_cell_check_options(const struct lstm_cell_options *options) {
  if (options == NULL) {
    return lstm_internal_refuse("A new cell needs its options.");
  }
  if (!are_sizes_allowed(options)) {
    return lstm_internal_refuse("A cell's sizes must be at least 1, and input_size + states_size must fit into an int.");
  }
  if (!lstm_internal_output_is_known(options->output)) {
    return lstm_internal_refuse(LSTM_UNKNOWN_OUTPUT_REASON);
  }
  if (!num_is_finite_non_negative(options->learning_rate)) {
    return lstm_internal_refuse(LSTM_LEARNING_RATE_REASON);
  }
  return 0;
}

/**
 * Create the parts of a cell whose size doesn't depend on the sequence: the weights, their
 * gradient, and what the backward pass works in.
 *
 * @param struct lstm_cell *cell
 *   The cell, whose sizes are set.
 *
 * @return int
 *   0 on success; otherwise 1, and the reason is logged. lstm_cell_destroy() frees the parts, also
 *   after a failure.
 */
static int create_parts(struct lstm_cell *cell) {
  cell->params = lstm_internal_parameters_create(cell);
  cell->gradients = lstm_internal_parameters_create(cell);
  cell->workspace = lstm_internal_workspace_create(cell);
  if (cell->params == NULL || cell->gradients == NULL || cell->workspace == NULL) {
    return lstm_internal_refuse("There is no memory for a cell's weights.");
  }
  return 0;
}

/** {@inheritdoc} */
struct lstm_cell* lstm_internal_cell_create_zeros(const struct lstm_cell_options *options) {
  if (lstm_internal_cell_check_options(options) != 0) {
    return NULL;
  }
  struct lstm_cell *cell = allocator_allocate_zeroed(1, sizeof(*cell));
  if (cell == NULL) {
    lstm_internal_log_refusal("There is no memory for a cell.");
    return NULL;
  }

  // The parts need the sizes.
  cell->input_size = options->input_size;
  cell->states_size = options->states_size;
  cell->output_size = options->output_size;
  cell->output_kind = options->output;
  cell->learning_rate = options->learning_rate;

  // The first step is always there, because the states before it are the program's to set.
  if (create_parts(cell) != 0 || lstm_internal_cell_reserve_steps(cell, 1) != 0) {
    lstm_cell_destroy(cell);
    return NULL;
  }
  return cell;
}

/** {@inheritdoc} */
struct lstm_cell* lstm_cell_create(const struct lstm_cell_options *options, vector_uniform_function uniform, void *state) {
  if (uniform == NULL) {
    lstm_internal_log_refusal("A new cell needs a generator for its weights.");
    return NULL;
  }
  struct lstm_cell *cell = lstm_internal_cell_create_zeros(options);
  if (cell == NULL) {
    return NULL;
  }
  if (lstm_internal_parameters_draw(cell->params, uniform, state) != 0) {
    lstm_cell_destroy(cell);
    return NULL;
  }
  return cell;
}

/** {@inheritdoc} */
void lstm_cell_destroy(struct lstm_cell *cell) {
  if (cell == NULL) {
    return;
  }
  for (int i = 0; i < cell->step_capacity; i++) {
    lstm_internal_cell_step_destroy(cell->steps[i]);
  }
  allocator_free(cell->steps);
  lstm_internal_parameters_destroy(cell->params);
  lstm_internal_parameters_destroy(cell->gradients);
  lstm_internal_workspace_destroy(cell->workspace);
  allocator_free(cell);
}

/**
 * Make the list of steps longer, and create the steps that are missing.
 *
 * @param struct lstm_cell *cell
 *   The cell. Its step_capacity counts the steps that exist, also after a failure.
 * @param int step_count
 *   How many steps it has then, more than now.
 *
 * @return int
 *   0 on success; otherwise 1, when the memory is missing.
 */
static int add_steps(struct lstm_cell *cell, int step_count) {
  struct lstm_cell_step **steps = allocator_resize(cell->steps, (size_t)step_count, sizeof(*steps));
  if (steps == NULL) {
    // The old list is still there.
    return 1;
  }
  cell->steps = steps;
  while (cell->step_capacity < step_count) {
    struct lstm_cell_step *step = lstm_internal_cell_step_create(cell);
    if (step == NULL) {
      return 1;
    }
    cell->steps[cell->step_capacity] = step;
    cell->step_capacity++;
  }
  return 0;
}

/** {@inheritdoc} */
int lstm_internal_cell_reserve_steps(struct lstm_cell *cell, int step_count) {
  if (step_count <= cell->step_capacity) {
    return 0;
  }
  if (add_steps(cell, step_count) != 0) {
    return lstm_internal_refuse("There is no memory for the steps of a sequence.");
  }
  return 0;
}

/** {@inheritdoc} */
int lstm_cell_reset(struct lstm_cell *cell) {
  if (lstm_internal_cell_is_missing(cell)) {
    return lstm_internal_refuse("There is no cell to reset.");
  }

  // Every cell has at least one step.
  struct lstm_cell_step *first = cell->steps[0];
  num_fill(0.0, first->hidden_state_before->items, (size_t)cell->states_size);
  num_fill(0.0, first->cell_state_before->items, (size_t)cell->states_size);
  return 0;
}
