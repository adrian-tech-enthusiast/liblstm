/**
 * @file lstm_cell.c
 * @brief The life of a cell: what it may be, its parts, and its room for the steps of a sequence. A
 *   program creates a cell here, and so does each model.
 */

#include <limits.h>
#include <math.h>
#include <allocator.h>
#include "lstm_cell.h"
#include "lstm_cell_parameters.h"
#include "lstm_cell_step.h"
#include "lstm_cell_workspace.h"
#include "lstm_log.h"
#include "lstm_output.h"

/** {@inheritdoc} */
int lstm_internal_is_finite_non_negative(double value) {
  return (isfinite(value) && value >= 0.0) ? 1 : 0;
}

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

/**
 * Check the options of a new cell, and log the reason when they are refused. A model leaves them to this
 * function too, so that each rule stands once.
 *
 * @param const struct lstm_cell_options *options
 *   The options.
 *
 * @return int
 *   0 when a cell can have them; otherwise 1.
 */
static int check_options(const struct lstm_cell_options *options) {
  if (options == NULL) {
    return lstm_internal_refuse("A new cell needs its options.");
  }
  if (!are_sizes_allowed(options)) {
    return lstm_internal_refuse("A cell's sizes must be at least 1, and input_size + states_size must fit into an int.");
  }
  if (!lstm_internal_output_is_known(options->output)) {
    return lstm_internal_refuse(LSTM_UNKNOWN_OUTPUT_REASON);
  }
  if (!lstm_internal_is_finite_non_negative(options->learning_rate)) {
    return lstm_internal_refuse(LSTM_LEARNING_RATE_REASON);
  }
  return 0;
}

/**
 * Create the parts of a cell whose size doesn't depend on the sequence: the weights, their gradient, and
 * what the backward pass works in.
 *
 * @param struct lstm_cell *cell
 *   The cell, whose sizes are set.
 *
 * @return int
 *   0 on success; otherwise 1, and the reason is logged. lstm_cell_destroy() frees the parts, also after
 *   a failure.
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
struct lstm_cell *lstm_internal_cell_create_zeros(const struct lstm_cell_options *options) {
  if (check_options(options) != 0) {
    return NULL;
  }
  struct lstm_cell *cell = allocator_allocate_zeroed(1, sizeof *cell);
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
struct lstm_cell *lstm_cell_create(const struct lstm_cell_options *options, vector_uniform_function uniform, void *state) {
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
 * Create one more step in a list that has room for it.
 *
 * @param struct lstm_cell *cell
 *   The cell. Its step_capacity counts the steps that exist, also after a failure.
 *
 * @return int
 *   0 on success; otherwise 1, and the reason is logged.
 */
static int add_step(struct lstm_cell *cell) {
  struct lstm_cell_step *step = lstm_internal_cell_step_create(cell);
  if (step == NULL) {
    return lstm_internal_refuse("There is no memory for the steps of a sequence.");
  }
  cell->steps[cell->step_capacity] = step;
  cell->step_capacity++;
  return 0;
}

/** {@inheritdoc} */
int lstm_internal_cell_reserve_steps(struct lstm_cell *cell, int step_count) {
  if (step_count <= cell->step_capacity) {
    return 0;
  }

  // When the list can't grow, the old one is still there.
  struct lstm_cell_step **steps = allocator_resize(cell->steps, (size_t)step_count, sizeof *steps);
  if (steps == NULL) {
    return lstm_internal_refuse("There is no memory for the steps of a sequence.");
  }
  cell->steps = steps;
  while (cell->step_capacity < step_count) {
    if (add_step(cell) != 0) {
      return 1;
    }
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
  for (int j = 0; j < cell->states_size; j++) {
    first->hidden_state_before->items[j] = 0.0;
    first->cell_state_before->items[j] = 0.0;
  }
  return 0;
}
