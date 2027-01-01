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
 * @file cell_backward.c
 * @brief The way back through a cell, which is backpropagation through time: the gradient of the
 *   loss goes from the last step to the first one, and gives that of every weight.
 *
 * With dh and dc, the gradients by the two states after a step, one step back calculates:
 *
 *   h_ = dh + what the loss reads of the hidden state at this step
 *   c_ = dc + h_ * o * (1 - tanh(c)^2)
 *   do = h_ * tanh(c) * o * (1 - o)
 *   df = c_ * (the c before) * f * (1 - f)
 *   di = c_ * g * i * (1 - i)
 *   dg = c_ * i * (1 - g^2)
 *   dW += d * x'  and  db += d          for each of the three gates and for the candidate, g
 *   dc = c_ * f
 *   dh = the states' part of Wf' * df + Wi' * di + Wc' * dg + Wo' * do
 *
 * docs/ has the derivation: LSTM-Backpropagation-Through-Time, as a PDF and as a picture.
 */

#include <stdbool.h>
#include <activation.h>
#include <num.h>
#include "../include/lstm_cell.h"
#include "cell.h"
#include "check.h"

/**
 * Add what the loss reads of the hidden state after a step.
 *
 * @param const struct lstm_cell *cell
 *   The cell. Its d_hidden_state is dh of the formulas, and becomes h_.
 * @param const struct lstm_way_back *way
 *   What goes back.
 * @param size_t step
 *   The step.
 */
static void add_read_part(const struct lstm_cell *cell, const struct lstm_way_back *way, size_t step) {
  size_t states_size = cell->shape.states_size;
  if (way->d_hidden_states != NULL) {
    num_add_multiple(1.0, &way->d_hidden_states[step * states_size], cell->d_hidden_state, states_size);
  }
  size_t first_output = cell->step_count - way->output_count;
  if (way->output_layer != NULL && step >= first_output) {
    const double *d_output = &way->d_outputs[(step - first_output) * way->output_layer->output_size];
    const double *hidden_state = lstm_internal_cell_get_part(cell, LSTM_STEP_HIDDEN_STATE, step);
    lstm_internal_layer_add_gradient(way->output_layer, d_output, hidden_state);
    lstm_internal_layer_add_input_gradient(way->output_layer, d_output, 0, cell->d_hidden_state, states_size);
  }
}

/**
 * Calculate the gradients by the sums of the four layers, and the one by the cell state before the
 * step.
 *
 * @param const struct lstm_cell *cell
 *   The cell. Its d_hidden_state is h_ of the formulas, and its d_cell_state is dc after the step,
 *   which becomes the one before it.
 * @param size_t step
 *   The step.
 */
static void calculate_sum_gradients(const struct lstm_cell *cell, size_t step) {
  const double *before = (step == 0) ? cell->first_cell_state : lstm_internal_cell_get_part(cell, LSTM_STEP_CELL_STATE, step - 1);
  const double *cell_state = lstm_internal_cell_get_part(cell, LSTM_STEP_CELL_STATE, step);
  const double *forget_gate = lstm_internal_cell_get_part(cell, LSTM_STEP_FORGET_GATE, step);
  const double *input_gate = lstm_internal_cell_get_part(cell, LSTM_STEP_INPUT_GATE, step);
  const double *candidate = lstm_internal_cell_get_part(cell, LSTM_STEP_CANDIDATE, step);
  const double *output_gate = lstm_internal_cell_get_part(cell, LSTM_STEP_OUTPUT_GATE, step);
  for (size_t j = 0; j < cell->shape.states_size; j++) {
    double f = forget_gate[j];
    double i = input_gate[j];
    double g = candidate[j];
    double o = output_gate[j];
    double state_tanh = activation_tanh(cell_state[j]);
    double by_h = cell->d_hidden_state[j];
    double by_c = cell->d_cell_state[j] + (by_h * o * (1.0 - (state_tanh * state_tanh)));
    cell->d_sums[LSTM_STEP_OUTPUT_GATE][j] = by_h * state_tanh * o * (1.0 - o);
    cell->d_sums[LSTM_STEP_FORGET_GATE][j] = by_c * before[j] * f * (1.0 - f);
    cell->d_sums[LSTM_STEP_INPUT_GATE][j] = by_c * g * i * (1.0 - i);
    cell->d_sums[LSTM_STEP_CANDIDATE][j] = by_c * i * (1.0 - (g * g));
    cell->d_cell_state[j] = by_c * f;
  }
}

/**
 * Add the gradients by the sums of the layers to those of their weights, and to the gradient by the
 * hidden state before the step, which all four layers read.
 *
 * @param const struct lstm_cell *cell
 *   The cell, after calculate_sum_gradients(). Its d_hidden_state is written.
 * @param size_t step
 *   The step.
 */
static void go_through_layers(const struct lstm_cell *cell, size_t step) {
  size_t input_size = cell->shape.input_size;
  size_t states_size = cell->shape.states_size;
  const double *read = &cell->steps.reads[step * (input_size + states_size)];
  num_clear(cell->d_hidden_state, states_size);
  for (size_t gate = 0; gate < LSTM_GATE_COUNT; gate++) {
    lstm_internal_layer_add_gradient(&cell->gates[gate], cell->d_sums[gate], read);
    lstm_internal_layer_add_input_gradient(&cell->gates[gate], cell->d_sums[gate], input_size, cell->d_hidden_state, states_size);
  }
}

/**
 * Calculate the gradient by the input of a step.
 *
 * @param const struct lstm_cell *cell
 *   The cell, after calculate_sum_gradients().
 * @param size_t step
 *   The step.
 */
static void calculate_input_gradient(const struct lstm_cell *cell, size_t step) {
  size_t input_size = cell->shape.input_size;
  double *d_input = &cell->steps.d_inputs[step * input_size];
  num_clear(d_input, input_size);
  for (size_t gate = 0; gate < LSTM_GATE_COUNT; gate++) {
    lstm_internal_layer_add_input_gradient(&cell->gates[gate], cell->d_sums[gate], 0, d_input, input_size);
  }
}

/** {@inheritdoc} */
void lstm_internal_cell_go_back(struct lstm_cell *cell, const struct lstm_way_back *way) {
  size_t states_size = cell->shape.states_size;
  if (way->d_last_states == NULL) {
    num_clear(cell->d_hidden_state, states_size);
    num_clear(cell->d_cell_state, states_size);
  } else {
    num_copy(way->d_last_states->hidden_state->items, cell->d_hidden_state, states_size);
    num_copy(way->d_last_states->cell_state->items, cell->d_cell_state, states_size);
  }
  for (size_t left = cell->step_count; left > 0; left--) {
    add_read_part(cell, way, left - 1);
    calculate_sum_gradients(cell, left - 1);
    go_through_layers(cell, left - 1);
    if (way->wants_d_inputs) {
      calculate_input_gradient(cell, left - 1);
    }
  }

  // The weights usually change now, and the steps belong to the old ones.
  cell->can_go_back = false;
}

/**
 * Check what goes back, and the places for what comes out.
 *
 * @param const struct lstm_cell *cell
 *   The cell, which has a sequence.
 * @param const struct lstm_backward_pass *pass
 *   The pass, or NULL.
 *
 * @return enum lstm_status
 *   LSTM_OK, LSTM_BAD_ARGUMENT, or LSTM_NOT_FINITE.
 */
static enum lstm_status check_pass(const struct lstm_cell *cell, const struct lstm_backward_pass *pass) {
  if (pass == NULL || (pass->d_hidden_states == NULL && pass->d_last_states == NULL)) {
    return LSTM_BAD_ARGUMENT;
  }
  size_t states_size = cell->shape.states_size;
  if (pass->d_hidden_states != NULL && !lstm_internal_has_shape(pass->d_hidden_states, cell->step_count, states_size)) {
    return LSTM_BAD_ARGUMENT;
  }
  if (pass->d_last_states != NULL && !lstm_internal_has_size(pass->d_last_states, states_size)) {
    return LSTM_BAD_ARGUMENT;
  }
  if (pass->d_first_states != NULL && !lstm_internal_has_size(pass->d_first_states, states_size)) {
    return LSTM_BAD_ARGUMENT;
  }
  if (pass->d_input != NULL && !lstm_internal_has_shape(pass->d_input, cell->step_count, cell->shape.input_size)) {
    return LSTM_BAD_ARGUMENT;
  }
  if (pass->d_hidden_states != NULL && !lstm_internal_is_finite(pass->d_hidden_states)) {
    return LSTM_NOT_FINITE;
  }
  return (pass->d_last_states == NULL || lstm_internal_has_finite_states(pass->d_last_states)) ? LSTM_OK : LSTM_NOT_FINITE;
}

/**
 * Tell whether everything that came out of the way back is finite: the gradients of the parameters,
 * and what the program asks for. The gradient by the first cell state needs no look of its own:
 * when it isn't finite, that of the candidate isn't either.
 *
 * @param const struct lstm_cell *cell
 *   The cell, after the way back.
 * @param const struct lstm_backward_pass *pass
 *   The pass.
 *
 * @return bool
 *   True when it is.
 */
static bool is_result_finite(const struct lstm_cell *cell, const struct lstm_backward_pass *pass) {
  bool is_finite = (pass->d_first_states == NULL || num_are_finite(cell->d_hidden_state, cell->shape.states_size));
  is_finite = is_finite && (pass->d_input == NULL || num_are_finite(cell->steps.d_inputs, cell->step_count * cell->shape.input_size));
  for (size_t gate = 0; gate < LSTM_GATE_COUNT && is_finite; gate++) {
    const struct lstm_layer *layer = &cell->gates[gate];
    is_finite = num_are_finite(layer->d_weights, layer->output_size * layer->input_size) && num_are_finite(layer->d_bias, layer->output_size);
  }
  return is_finite;
}

/** {@inheritdoc} */
enum lstm_status lstm_cell_backward(struct lstm_cell *cell, const struct lstm_backward_pass *pass) {
  if (cell == NULL || !cell->can_go_back) {
    return LSTM_BAD_ARGUMENT;
  }
  enum lstm_status status = check_pass(cell, pass);
  if (status != LSTM_OK) {
    return status;
  }
  const double *d_hidden_states = (pass->d_hidden_states == NULL) ? NULL : pass->d_hidden_states->items;
  const struct lstm_way_back way = {.d_hidden_states = d_hidden_states, .d_last_states = pass->d_last_states, .wants_d_inputs = (pass->d_input != NULL)};
  lstm_internal_cell_clear_gradient(cell);
  lstm_internal_cell_go_back(cell, &way);
  if (!is_result_finite(cell, pass)) {
    return LSTM_RESULT_NOT_FINITE;
  }
  if (pass->d_first_states != NULL) {
    num_copy(cell->d_hidden_state, pass->d_first_states->hidden_state->items, cell->shape.states_size);
    num_copy(cell->d_cell_state, pass->d_first_states->cell_state->items, cell->shape.states_size);
  }
  if (pass->d_input != NULL) {
    num_copy(cell->steps.d_inputs, pass->d_input->items, cell->step_count * cell->shape.input_size);
  }
  return LSTM_OK;
}
