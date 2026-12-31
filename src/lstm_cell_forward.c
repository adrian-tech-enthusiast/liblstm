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
 * @file lstm_cell_forward.c
 * @brief The forward pass: a sequence goes through the cell, one step after the other, and each
 *   step keeps what the way back needs. The formulas of a step stand at lstm_cell_forward() in the
 *   header.
 */

#include <activation.h>
#include <num.h>
#include "lstm_cell.h"
#include "lstm_cell_forward.h"
#include "lstm_log.h"
#include "lstm_output.h"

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
  if (!vector_has_values(input) || input->count != cell->input_size) {
    return lstm_internal_refuse("Each step needs a vector with input_size numbers.");
  }
  if (!num_are_finite(input->items, (size_t)cell->input_size)) {
    return lstm_internal_refuse("An input isn't a finite number.");
  }
  return 0;
}

/** {@inheritdoc} */
int lstm_internal_cell_check_inputs(const struct lstm_cell *cell, struct vector *const *inputs, int step_count) {
  if (inputs == NULL || step_count < 1) {
    return lstm_internal_refuse("A sequence needs inputs and at least one step.");
  }
  if (!lstm_internal_output_is_known(cell->output_kind)) {
    return lstm_internal_refuse(LSTM_UNKNOWN_OUTPUT_REASON);
  }
  for (int i = 0; i < step_count; i++) {
    if (check_input(cell, inputs[i]) != 0) {
      return 1;
    }
  }
  return 0;
}

/**
 * Check the two states that the first step starts from, which a program may have set, and log the
 * reason when they are refused.
 *
 * @param const struct lstm_cell *cell
 *   The cell.
 *
 * @return int
 *   0 when both are finite; otherwise 1.
 */
static int check_first_states(const struct lstm_cell *cell) {
  const struct lstm_cell_step *first = cell->steps[0];
  size_t count = (size_t)cell->states_size;
  if (!num_are_finite(first->hidden_state_before->items, count) || !num_are_finite(first->cell_state_before->items, count)) {
    return lstm_internal_refuse("A state before the first step isn't a finite number. lstm_cell_reset() sets them to zero.");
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
  size_t columns = (size_t)layer.weights->columns;
  for (int row = 0; row < layer.weights->rows; row++) {
    const double *weights = &layer.weights->items[(size_t)row * columns];
    double sum = num_sum_products(0.0, weights, x->items, columns);
    result->items[row] = activation(sum + layer.bias->items[row]);
  }
}

/**
 * Let a step start from what the step before it gave.
 *
 * @param const struct lstm_cell_step *previous
 *   The step before it.
 * @param struct lstm_cell_step *step
 *   The step.
 */
static void take_states(const struct lstm_cell_step *previous, struct lstm_cell_step *step) {
  size_t count = (size_t)step->hidden_state_before->count;
  num_copy(previous->hidden_state_after->items, step->hidden_state_before->items, count);
  num_copy(previous->cell_state_after->items, step->cell_state_before->items, count);
}

/** {@inheritdoc} */
void lstm_internal_cell_take_input(struct lstm_cell *cell, int index, const double *input) {
  // It stands in front of the hidden state, which run_step() adds.
  num_copy(input, cell->steps[index]->gate_input->items, (size_t)cell->input_size);
}

/**
 * Complete what the gates and the candidate read: the hidden state before the step stands behind
 * the input.
 *
 * @param const struct lstm_cell *cell
 *   The cell.
 * @param struct lstm_cell_step *step
 *   The step, whose hidden_state_before is set.
 */
static void add_hidden_state(const struct lstm_cell *cell, struct lstm_cell_step *step) {
  double *place = &step->gate_input->items[cell->input_size];
  num_copy(step->hidden_state_before->items, place, (size_t)cell->states_size);
}

/**
 * Compute the three gates of a step, and its candidate.
 *
 * @param const struct lstm_cell_trainable_params *parameters
 *   The cell's weights and biases.
 * @param struct lstm_cell_step *step
 *   The step, whose gate_input is set.
 */
static void compute_gates(const struct lstm_cell_trainable_params *parameters, struct lstm_cell_step *step) {
  const struct lstm_layer *layers = parameters->layers;
  compute_layer(layers[LSTM_FORGET_GATE], step->gate_input, activation_sigmoid, step->forget_gate);
  compute_layer(layers[LSTM_INPUT_GATE], step->gate_input, activation_sigmoid, step->input_gate);
  compute_layer(layers[LSTM_CANDIDATE], step->gate_input, activation_tanh, step->candidate);
  compute_layer(layers[LSTM_OUTPUT_GATE], step->gate_input, activation_sigmoid, step->output_gate);
}

/**
 * Compute the two states after a step: c = f * (the c before) + i * g, and h = o * tanh(c).
 *
 * @param struct lstm_cell_step *step
 *   The step, whose gates and candidate are computed.
 */
static void compute_states(struct lstm_cell_step *step) {
  for (int j = 0; j < step->cell_state_after->count; j++) {
    double kept = step->forget_gate->items[j] * step->cell_state_before->items[j];
    double added = step->input_gate->items[j] * step->candidate->items[j];
    double state = kept + added;
    step->cell_state_after->items[j] = state;
    step->hidden_state_after->items[j] = step->output_gate->items[j] * activation_tanh(state);
  }
}

/** {@inheritdoc} */
int lstm_internal_cell_run_step(struct lstm_cell *cell, int index) {
  struct lstm_cell_step *step = cell->steps[index];
  if (index > 0) {
    take_states(cell->steps[index - 1], step);
  }
  add_hidden_state(cell, step);
  compute_gates(cell->params, step);
  compute_states(step);
  compute_layer(cell->params->layers[LSTM_CELL_OUTPUT], step->hidden_state_after, activation_identity, step->raw_output);

  // The states before the step are finite, so a sum that isn't a number reaches the raw output. One
  // that is infinite only opens or closes its gate.
  if (!num_are_finite(step->raw_output->items, (size_t)cell->output_size)) {
    return lstm_internal_refuse("The output of a step isn't a finite number.");
  }
  lstm_internal_output_show(cell->output_kind, step->raw_output, step->output);
  return 0;
}

/** {@inheritdoc} */
int lstm_internal_cell_run_steps(struct lstm_cell *cell, int step_count) {
  for (int i = 0; i < step_count; i++) {
    if (lstm_internal_cell_run_step(cell, i) != 0) {
      return 1;
    }
  }
  cell->step_count = step_count;
  return 0;
}

/** {@inheritdoc} */
int lstm_internal_cell_run(struct lstm_cell *cell, struct vector *const *inputs, int step_count) {
  if (lstm_internal_cell_reserve_steps(cell, step_count) != 0) {
    return 1;
  }

  // One of them can be the output of a step, which the first step that runs would overwrite.
  for (int i = 0; i < step_count; i++) {
    lstm_internal_cell_take_input(cell, i, inputs[i]->items);
  }
  return lstm_internal_cell_run_steps(cell, step_count);
}

/** {@inheritdoc} */
int lstm_cell_forward(struct lstm_cell *cell, struct vector *const *inputs, int step_count) {
  if (lstm_internal_cell_is_missing(cell)) {
    return lstm_internal_refuse("There is no cell for a sequence.");
  }

  // After a refusal, the backward pass must not find the sequence before this one.
  cell->step_count = 0;
  if (lstm_internal_cell_check_inputs(cell, inputs, step_count) != 0 || check_first_states(cell) != 0) {
    return 1;
  }
  return lstm_internal_cell_run(cell, inputs, step_count);
}
