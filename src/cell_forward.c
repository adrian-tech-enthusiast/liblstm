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
 * @file cell_forward.c
 * @brief The way forward through a cell: a sequence goes from the first step to the last one, and
 *   each step keeps what the way back needs. The formulas of a step stand at the top of
 *   lstm_cell.h.
 */

#include <stdbool.h>
#include <activation.h>
#include <num.h>
#include "../include/lstm_cell.h"
#include "cell.h"
#include "check.h"

/**
 * Check the sequence, the states and the places of a pass.
 *
 * @param const struct lstm_cell *cell
 *   The cell.
 * @param const struct lstm_forward_pass *pass
 *   The pass, or NULL.
 *
 * @return enum lstm_status
 *   LSTM_OK, LSTM_BAD_ARGUMENT, or LSTM_NOT_FINITE.
 */
static enum lstm_status check_pass(const struct lstm_cell *cell, const struct lstm_forward_pass *pass) {
  if (pass == NULL || !matrix_has_values(pass->input)) {
    return LSTM_BAD_ARGUMENT;
  }
  size_t states_size = cell->shape.states_size;
  if (pass->first_states != NULL && !lstm_internal_has_size(pass->first_states, states_size)) {
    return LSTM_BAD_ARGUMENT;
  }
  if (pass->last_states != NULL && !lstm_internal_has_size(pass->last_states, states_size)) {
    return LSTM_BAD_ARGUMENT;
  }
  if (pass->hidden_states != NULL && !lstm_internal_has_shape(pass->hidden_states, pass->input->row_count, states_size)) {
    return LSTM_BAD_ARGUMENT;
  }
  if (pass->first_states != NULL && !lstm_internal_has_finite_states(pass->first_states)) {
    return LSTM_NOT_FINITE;
  }
  return lstm_internal_check_input(pass->input, cell->shape.input_size);
}

/**
 * Give what the gates read at a step.
 *
 * @param const struct lstm_cell *cell
 *   The cell.
 * @param size_t step
 *   The step.
 *
 * @return double*
 *   The input of the step, and behind it the hidden state before it.
 */
static double* get_read(const struct lstm_cell *cell, size_t step) {
  return &cell->steps.reads[step * (cell->shape.input_size + cell->shape.states_size)];
}

/**
 * Copy the sequence and the states that it starts from into the cell. After this, nothing of the
 * program is read any more, so the places for the results can be the same memory.
 *
 * @param struct lstm_cell *cell
 *   The cell, which has room for the sequence.
 * @param const struct lstm_forward_pass *pass
 *   The pass, which is checked.
 */
static void take_sequence(struct lstm_cell *cell, const struct lstm_forward_pass *pass) {
  size_t input_size = cell->shape.input_size;
  size_t states_size = cell->shape.states_size;
  for (size_t step = 0; step < pass->input->row_count; step++) {
    double *read = get_read(cell, step);
    const double *input = matrix_view_row(pass->input, step);
    num_copy(input, read, input_size);
  }
  double *first_hidden_state = &cell->steps.reads[input_size];
  if (pass->first_states == NULL) {
    num_clear(first_hidden_state, states_size);
    num_clear(cell->first_cell_state, states_size);
    return;
  }
  num_copy(pass->first_states->hidden_state->items, first_hidden_state, states_size);
  num_copy(pass->first_states->cell_state->items, cell->first_cell_state, states_size);
}

/**
 * Calculate the values of one layer of a step: the activation of its sums.
 *
 * @param const struct lstm_cell *cell
 *   The cell, with the sums of the step in the place of the values.
 * @param enum lstm_step_part gate
 *   Which layer.
 * @param size_t step
 *   The step.
 * @param activation_function activation
 *   The sigmoid for a gate, and the hyperbolic tangent for the candidate.
 */
static void activate(const struct lstm_cell *cell, enum lstm_step_part gate, size_t step, activation_function activation) {
  double *values = lstm_internal_cell_get_part(cell, gate, step);
  for (size_t i = 0; i < cell->shape.states_size; i++) {
    values[i] = activation(values[i]);
  }
}

/**
 * Calculate the two states after a step: c = f * (the c before) + i * g, and h = o * tanh(c).
 *
 * @param const struct lstm_cell *cell
 *   The cell, after the layers of the step.
 * @param size_t step
 *   The step.
 */
static void calculate_states(const struct lstm_cell *cell, size_t step) {
  const double *before = (step == 0) ? cell->first_cell_state : lstm_internal_cell_get_part(cell, LSTM_STEP_CELL_STATE, step - 1);
  const double *forget_gate = lstm_internal_cell_get_part(cell, LSTM_STEP_FORGET_GATE, step);
  const double *input_gate = lstm_internal_cell_get_part(cell, LSTM_STEP_INPUT_GATE, step);
  const double *candidate = lstm_internal_cell_get_part(cell, LSTM_STEP_CANDIDATE, step);
  const double *output_gate = lstm_internal_cell_get_part(cell, LSTM_STEP_OUTPUT_GATE, step);
  double *cell_state = lstm_internal_cell_get_part(cell, LSTM_STEP_CELL_STATE, step);
  double *hidden_state = lstm_internal_cell_get_part(cell, LSTM_STEP_HIDDEN_STATE, step);
  for (size_t i = 0; i < cell->shape.states_size; i++) {
    double kept = forget_gate[i] * before[i];
    double added = input_gate[i] * candidate[i];
    cell_state[i] = kept + added;
    hidden_state[i] = output_gate[i] * activation_tanh(cell_state[i]);
  }
}

/**
 * Run one step: its layers, and then its states.
 *
 * @param const struct lstm_cell *cell
 *   The cell, which has the input of the step and all steps before it.
 * @param size_t step
 *   The step.
 */
static void run_step(const struct lstm_cell *cell, size_t step) {
  double *read = get_read(cell, step);
  if (step > 0) {
    const double *hidden_state = lstm_internal_cell_get_part(cell, LSTM_STEP_HIDDEN_STATE, step - 1);
    num_copy(hidden_state, &read[cell->shape.input_size], cell->shape.states_size);
  }

  // The sums of all four layers stand side by side, from those of the forget gate on.
  double *sums = lstm_internal_cell_get_part(cell, LSTM_STEP_FORGET_GATE, step);
  const struct dense_forward_pass pass = {.input = read, .output = sums, .row_count = 1};
  lstm_internal_layer_go_forward(cell->gates, &pass);
  activate(cell, LSTM_STEP_FORGET_GATE, step, activation_sigmoid);
  activate(cell, LSTM_STEP_INPUT_GATE, step, activation_sigmoid);
  activate(cell, LSTM_STEP_CANDIDATE, step, activation_tanh);
  activate(cell, LSTM_STEP_OUTPUT_GATE, step, activation_sigmoid);
  calculate_states(cell, step);
}

/**
 * Give the results of a sequence to the program.
 *
 * @param const struct lstm_cell *cell
 *   The cell, after the sequence.
 * @param const struct lstm_forward_pass *pass
 *   The pass, with the places for the results.
 */
static void give_results(const struct lstm_cell *cell, const struct lstm_forward_pass *pass) {
  size_t states_size = cell->shape.states_size;
  size_t last_step = pass->input->row_count - 1;
  if (pass->last_states != NULL) {
    const double *hidden_state = lstm_internal_cell_get_part(cell, LSTM_STEP_HIDDEN_STATE, last_step);
    const double *cell_state = lstm_internal_cell_get_part(cell, LSTM_STEP_CELL_STATE, last_step);
    num_copy(hidden_state, pass->last_states->hidden_state->items, states_size);
    num_copy(cell_state, pass->last_states->cell_state->items, states_size);
  }
  if (pass->hidden_states != NULL) {
    num_copy(cell->steps.hidden_states, pass->hidden_states->items, pass->input->row_count * states_size);
  }
}

/**
 * Run a sequence that the cell has room for.
 *
 * @param struct lstm_cell *cell
 *   The cell. Its steps are written.
 * @param const struct lstm_forward_pass *pass
 *   The pass, which is checked.
 *
 * @return enum lstm_status
 *   LSTM_OK, or LSTM_RESULT_NOT_FINITE. Only the hidden states are looked at: a cell state that is
 *   NaN gives one of them that is too, and none can become infinite, because a step adds less than
 *   1 to it.
 */
static enum lstm_status run_sequence(struct lstm_cell *cell, const struct lstm_forward_pass *pass) {
  size_t step_count = pass->input->row_count;
  take_sequence(cell, pass);
  for (size_t step = 0; step < step_count; step++) {
    run_step(cell, step);
  }
  size_t value_count = step_count * cell->shape.states_size;
  return num_are_finite(cell->steps.hidden_states, value_count) ? LSTM_OK : LSTM_RESULT_NOT_FINITE;
}

/** {@inheritdoc} */
enum lstm_status lstm_cell_forward(struct lstm_cell *cell, const struct lstm_forward_pass *pass) {
  if (cell == NULL) {
    return LSTM_BAD_ARGUMENT;
  }

  // After a refusal, nobody can go back through the sequence before this one.
  cell->step_count = 0;
  cell->can_go_back = false;
  enum lstm_status status = check_pass(cell, pass);
  if (status != LSTM_OK) {
    return status;
  }
  status = lstm_internal_cell_reserve(cell, pass->input->row_count);
  if (status != LSTM_OK) {
    return status;
  }
  status = run_sequence(cell, pass);
  if (status != LSTM_OK) {
    return status;
  }
  cell->step_count = pass->input->row_count;
  cell->can_go_back = true;
  give_results(cell, pass);
  return LSTM_OK;
}

/** {@inheritdoc} */
const double* lstm_cell_view_step(const struct lstm_cell *cell, enum lstm_step_part part, size_t step) {
  if (cell == NULL || step >= cell->step_count || !num_is_int_between((int)part, 0, LSTM_STEP_PART_COUNT - 1)) {
    return NULL;
  }
  return lstm_internal_cell_get_part(cell, part, step);
}
