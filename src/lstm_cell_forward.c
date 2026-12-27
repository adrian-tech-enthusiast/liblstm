/**
 * @file lstm_cell_forward.c
 * @brief The forward pass: a sequence goes through the cell, one step after the other, and each step
 *   keeps what the way back needs. The formulas of a step stand at lstm_cell_forward() in the header.
 */

#include <math.h>
#include <activation.h>
#include "lstm_cell.h"
#include "lstm_cell_forward.h"
#include "lstm_cell_parameters.h"
#include "lstm_log.h"
#include "lstm_output.h"

/** {@inheritdoc} */
int lstm_internal_are_finite(const double *values, int count) {
  for (int i = 0; i < count; i++) {
    if (!isfinite(values[i])) {
      return 0;
    }
  }
  return 1;
}

/**
 * Check the input of one step, and log the reason when it is refused.
 *
 * @param const struct lstm_cell *cell
 *   The cell.
 * @param const struct vector *input
 *   The input.
 *
 * @return int
 *   0 when the step can read it; otherwise 1.
 */
static int check_input(const struct lstm_cell *cell, const struct vector *input) {
  if (input == NULL || input->capacity != cell->input_size) {
    return lstm_internal_refuse("Each step needs a vector with input_size numbers.");
  }
  if (!lstm_internal_are_finite(input->items, cell->input_size)) {
    return lstm_internal_refuse("An input isn't a finite number.");
  }
  return 0;
}

/** {@inheritdoc} */
int lstm_internal_cell_check_inputs(const struct lstm_cell *cell, struct vector *const *inputs, int step_count) {
  if (cell == NULL || inputs == NULL || step_count < 1) {
    return lstm_internal_refuse("A sequence needs a cell, inputs and at least one step.");
  }
  if (!lstm_internal_output_is_known(cell->output_kind)) {
    return lstm_internal_refuse("The cell's kind of output isn't one of enum lstm_output.");
  }
  for (int i = 0; i < step_count; i++) {
    if (check_input(cell, inputs[i]) != 0) {
      return 1;
    }
  }
  return 0;
}

/**
 * Compute one layer: activation(weights * x + bias).
 *
 * @param struct lstm_layer layer
 *   The layer.
 * @param const struct vector *x
 *   What it reads, a number for each column.
 * @param vector_walk_function activation
 *   The activation function.
 * @param struct vector *result
 *   Where the result is written, a number for each row.
 */
static void compute_layer(struct lstm_layer layer, const struct vector *x, vector_walk_function activation, struct vector *result) {
  // The compiler can do several numbers at once when the ends and the addresses can't change in the loop.
  int columns = layer.weights->columns;
  const double *values = x->items;
  for (int row = 0; row < layer.weights->rows; row++) {
    const double *weights = &layer.weights->items[(size_t)row * (size_t)columns];
    double sum = 0.0;
    for (int column = 0; column < columns; column++) {
      sum += weights[column] * values[column];
    }
    result->items[row] = activation(sum + layer.bias->items[row]);
  }
}

/**
 * Let a step start from what the step before it gave.
 *
 * @param const struct lstm_cell_timestamp *previous
 *   The step before it.
 * @param struct lstm_cell_timestamp *step
 *   The step.
 */
static void take_states(const struct lstm_cell_timestamp *previous, struct lstm_cell_timestamp *step) {
  for (int j = 0; j < step->in_h->capacity; j++) {
    step->in_h->items[j] = previous->out_h->items[j];
    step->in_c->items[j] = previous->out_c->items[j];
  }
}

/**
 * Write what the four gates read: the input, followed by the hidden state before the step.
 *
 * @param const struct lstm_cell *cell
 *   The cell.
 * @param const double *input
 *   The step's input.
 * @param struct lstm_cell_timestamp *step
 *   The step, whose in_h is set.
 */
static void write_gate_input(const struct lstm_cell *cell, const double *input, struct lstm_cell_timestamp *step) {
  for (int k = 0; k < cell->input_size; k++) {
    step->cache_x->items[k] = input[k];
  }
  for (int j = 0; j < cell->states_size; j++) {
    step->cache_x->items[cell->input_size + j] = step->in_h->items[j];
  }
}

/**
 * Compute the four gates of a step.
 *
 * @param const struct lstm_cell_trainable_params *parameters
 *   The cell's weights and biases.
 * @param struct lstm_cell_timestamp *step
 *   The step, whose cache_x is set.
 */
static void compute_gates(const struct lstm_cell_trainable_params *parameters, struct lstm_cell_timestamp *step) {
  struct lstm_layer forget_gate = {.weights = parameters->w_f, .bias = parameters->b_f};
  struct lstm_layer input_gate = {.weights = parameters->w_i, .bias = parameters->b_i};
  struct lstm_layer candidate = {.weights = parameters->w_c, .bias = parameters->b_c};
  struct lstm_layer output_gate = {.weights = parameters->w_o, .bias = parameters->b_o};
  compute_layer(forget_gate, step->cache_x, isigmoid, step->cache_f);
  compute_layer(input_gate, step->cache_x, isigmoid, step->cache_i);
  compute_layer(candidate, step->cache_x, itanh, step->cache_c);
  compute_layer(output_gate, step->cache_x, isigmoid, step->cache_o);
}

/**
 * Compute the two states after a step: c = f * (the c before) + i * g, and h = o * tanh(c).
 *
 * @param struct lstm_cell_timestamp *step
 *   The step, whose gates are computed.
 */
static void compute_states(struct lstm_cell_timestamp *step) {
  for (int j = 0; j < step->out_c->capacity; j++) {
    double kept = step->cache_f->items[j] * step->in_c->items[j];
    double added = step->cache_i->items[j] * step->cache_c->items[j];
    double state = kept + added;
    step->out_c->items[j] = state;
    step->out_h->items[j] = step->cache_o->items[j] * itanh(state);
  }
}

/** {@inheritdoc} */
int lstm_internal_cell_run_step(struct lstm_cell *cell, int index, const double *input) {
  struct lstm_cell_timestamp *step = cell->timestamps[index];
  if (index > 0) {
    take_states(cell->timestamps[index - 1], step);
  }
  write_gate_input(cell, input, step);
  compute_gates(cell->params, step);
  compute_states(step);
  struct lstm_layer output = {.weights = cell->params->w_y, .bias = cell->params->b_y};
  compute_layer(output, step->out_h, identity, step->raw_output);
  lstm_internal_output_show(cell->output_kind, step->raw_output, step->output);

  // Whatever went wrong on the way, such as a sum that is too large, reaches the output.
  if (!lstm_internal_are_finite(step->raw_output->items, cell->output_size)) {
    return lstm_internal_refuse("The output of a step isn't a finite number.");
  }
  return 0;
}

/** {@inheritdoc} */
int lstm_internal_cell_run(struct lstm_cell *cell, struct vector *const *inputs, int step_count) {
  cell->step_count = 0;
  if (lstm_internal_cell_reserve_steps(cell, step_count) != 0) {
    return 1;
  }
  for (int i = 0; i < step_count; i++) {
    if (lstm_internal_cell_run_step(cell, i, inputs[i]->items) != 0) {
      return 1;
    }
  }
  cell->step_count = step_count;
  return 0;
}

/** {@inheritdoc} */
int lstm_cell_forward(struct lstm_cell *cell, struct vector *const *inputs, int step_count) {
  if (lstm_internal_cell_check_inputs(cell, inputs, step_count) != 0) {
    return 1;
  }
  return lstm_internal_cell_run(cell, inputs, step_count);
}
