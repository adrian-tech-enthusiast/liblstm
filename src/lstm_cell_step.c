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
 * @file lstm_cell_step.c
 * @brief The memory of one step of a sequence: its states, its gates and its output. The cell makes
 *   one for each step of its longest sequence, and uses it again for every later sequence.
 */

#include <allocator.h>
#include "lstm_cell_step.h"
#include "lstm_vectors.h"

/**
 * Create the vectors of a step.
 *
 * @param const struct lstm_cell *cell
 *   The cell, whose sizes are set.
 * @param struct lstm_cell_step *step
 *   The step.
 *
 * @return int
 *   0 on success; otherwise 1, when the memory is missing.
 */
static int create_step_vectors(const struct lstm_cell *cell, struct lstm_cell_step *step) {
  struct vector **const states[] = {&step->hidden_state_before, &step->cell_state_before, &step->hidden_state_after, &step->cell_state_after};
  struct vector **const outputs[] = {&step->output, &step->raw_output, &step->error};
  struct vector **const gates[] = {&step->forget_gate, &step->input_gate, &step->candidate, &step->output_gate};
  struct vector **const gate_inputs[] = {&step->gate_input};
  int status = lstm_internal_create_vectors(states, sizeof(states) / sizeof(states[0]), cell->states_size);
  status |= lstm_internal_create_vectors(outputs, sizeof(outputs) / sizeof(outputs[0]), cell->output_size);
  status |= lstm_internal_create_vectors(gates, sizeof(gates) / sizeof(gates[0]), cell->states_size);
  status |= lstm_internal_create_vectors(gate_inputs, 1, cell->input_size + cell->states_size);
  return status;
}

/** {@inheritdoc} */
struct lstm_cell_step* lstm_internal_cell_step_create(const struct lstm_cell *cell) {
  struct lstm_cell_step *step = allocator_allocate_zeroed(1, sizeof(*step));
  if (step == NULL) {
    return NULL;
  }
  if (create_step_vectors(cell, step) != 0) {
    lstm_internal_cell_step_destroy(step);
    return NULL;
  }
  return step;
}

/** {@inheritdoc} */
void lstm_internal_cell_step_destroy(struct lstm_cell_step *step) {
  // vector_destroy() does nothing for NULL.
  vector_destroy(step->hidden_state_before);
  vector_destroy(step->cell_state_before);
  vector_destroy(step->hidden_state_after);
  vector_destroy(step->cell_state_after);
  vector_destroy(step->output);
  vector_destroy(step->raw_output);
  vector_destroy(step->error);
  vector_destroy(step->forget_gate);
  vector_destroy(step->input_gate);
  vector_destroy(step->candidate);
  vector_destroy(step->output_gate);
  vector_destroy(step->gate_input);
  allocator_free(step);
}
