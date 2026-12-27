/**
 * @file lstm_cell.c
 * @brief The life of a cell: what it may be, its parts, and its room for the steps of a sequence. A
 *   program creates a cell here, and so does each model.
 */

#include <limits.h>
#include <math.h>
#include <allocator.h>
#include "lstm_cell.h"
#include "lstm_cell_backward.h"
#include "lstm_cell_parameters.h"
#include "lstm_cell_step.h"
#include "lstm_log.h"

/** {@inheritdoc} */
int lstm_internal_is_finite_non_negative(double value) {
  return (isfinite(value) && value >= 0.0) ? 1 : 0;
}

/**
 * Tell whether a cell can have these sizes.
 *
 * @param int units
 *   For how many steps the cell makes room.
 * @param int input_size
 *   How many numbers one step reads.
 * @param int output_size
 *   How many numbers one step gives.
 * @param int states_size
 *   How many numbers each of the two states has.
 *
 * @return int
 *   1 when each is at least 1, and a gate's columns, input_size + states_size, fit into an int;
 *   otherwise 0.
 */
static int are_sizes_allowed(int units, int input_size, int output_size, int states_size) {
  if (units < 1 || output_size < 1) {
    return 0;
  }
  if (input_size < 1 || states_size < 1) {
    return 0;
  }
  return (input_size <= INT_MAX - states_size) ? 1 : 0;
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
struct lstm_cell *lstm_internal_cell_create_zeros(int units, int input_size, int output_size, int states_size, double learning_rate) {
  if (!are_sizes_allowed(units, input_size, output_size, states_size)) {
    lstm_internal_log_refusal("A cell's sizes must be at least 1, and input_size + states_size must fit into an int.");
    return NULL;
  }
  if (!lstm_internal_is_finite_non_negative(learning_rate)) {
    lstm_internal_log_refusal("A cell's learning rate must be a finite number that isn't negative.");
    return NULL;
  }
  struct lstm_cell *cell = allocator_allocate_zeroed(1, sizeof *cell);
  if (cell == NULL) {
    lstm_internal_log_refusal("There is no memory for a cell.");
    return NULL;
  }

  // The parts need the sizes.
  cell->input_size = input_size;
  cell->output_size = output_size;
  cell->states_size = states_size;
  cell->output_kind = LSTM_OUTPUT_NUMBER;
  cell->learning_rate = learning_rate;
  if (create_parts(cell) != 0 || lstm_internal_cell_reserve_steps(cell, units) != 0) {
    lstm_cell_destroy(cell);
    return NULL;
  }
  return cell;
}

/** {@inheritdoc} */
struct lstm_cell *lstm_cell_create(int units, int input_size, int output_size, int states_size, double learning_rate, vector_uniform_function uniform, void *state) {
  if (uniform == NULL) {
    lstm_internal_log_refusal("A new cell needs a generator for its weights.");
    return NULL;
  }
  struct lstm_cell *cell = lstm_internal_cell_create_zeros(units, input_size, output_size, states_size, learning_rate);
  if (cell == NULL) {
    return NULL;
  }
  lstm_internal_parameters_draw(cell->params, uniform, state);
  return cell;
}

/** {@inheritdoc} */
void lstm_cell_destroy(struct lstm_cell *cell) {
  if (cell == NULL) {
    return;
  }
  for (int i = 0; i < cell->units; i++) {
    lstm_internal_cell_step_destroy(cell->timestamps[i]);
  }
  allocator_free(cell->timestamps);
  lstm_internal_parameters_destroy(cell->params);
  lstm_internal_parameters_destroy(cell->gradients);
  lstm_internal_workspace_destroy(cell->workspace);
  allocator_free(cell);
}

/**
 * Create one more step in a list that has room for it.
 *
 * @param struct lstm_cell *cell
 *   The cell. Its units count the steps that exist, also after a failure.
 *
 * @return int
 *   0 on success; otherwise 1, and the reason is logged.
 */
static int add_step(struct lstm_cell *cell) {
  struct lstm_cell_timestamp *step = lstm_internal_cell_step_create(cell);
  if (step == NULL) {
    return lstm_internal_refuse("There is no memory for the steps of a sequence.");
  }
  cell->timestamps[cell->units] = step;
  cell->units++;
  return 0;
}

/** {@inheritdoc} */
int lstm_internal_cell_reserve_steps(struct lstm_cell *cell, int step_count) {
  if (step_count <= cell->units) {
    return 0;
  }

  // When the list can't grow, the old one is still there.
  struct lstm_cell_timestamp **steps = allocator_resize(cell->timestamps, (size_t)step_count, sizeof *steps);
  if (steps == NULL) {
    return lstm_internal_refuse("There is no memory for the steps of a sequence.");
  }
  cell->timestamps = steps;
  while (cell->units < step_count) {
    if (add_step(cell) != 0) {
      return 1;
    }
  }
  return 0;
}

/** {@inheritdoc} */
int lstm_cell_reset(struct lstm_cell *cell) {
  if (cell == NULL) {
    return lstm_internal_refuse("There is no cell to reset.");
  }

  // Every cell has at least one step.
  struct lstm_cell_timestamp *first = cell->timestamps[0];
  for (int j = 0; j < cell->states_size; j++) {
    first->in_h->items[j] = 0.0;
    first->in_c->items[j] = 0.0;
  }
  return 0;
}
