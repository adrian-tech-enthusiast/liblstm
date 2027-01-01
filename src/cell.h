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
 * @file cell.h
 * @brief What a cell is made of, and the steps of its two passes that a model and a pair use too.
 */

#ifndef CELL_H
#define CELL_H

#include <stdbool.h>
#include <stddef.h>
#include "../include/lstm_cell.h"
#include "layer.h"

/**
 * How many layers a cell has: the forget gate, the input gate, the candidate and the output gate.
 * They are the first parts of enum lstm_step_part, and stand in the same order.
 */
#define LSTM_GATE_COUNT 4

/**
 * How many parts of a step there are in enum lstm_step_part.
 */
#define LSTM_STEP_PART_COUNT 6

/**
 * How many blocks of parameters a cell has.
 */
#define LSTM_CELL_BLOCKS (LSTM_GATE_COUNT * LSTM_LAYER_BLOCKS)

/**
 * The memory for the steps of a sequence, in arrays with a row for each step.
 */
struct lstm_steps {

  /**
   * How many steps there is room for.
   *
   * @var size_t capacity.
   */
  size_t capacity;

  /**
   * What the gates read at each step: the input, and behind it the hidden state before the step.
   *
   * @var double *reads.
   */
  double *reads;

  /**
   * The values of the three gates and of the candidate at each step: LSTM_GATE_COUNT times
   * states_size numbers, in the order of enum lstm_step_part.
   *
   * @var double *gate_values.
   */
  double *gate_values;

  /**
   * The cell state after each step.
   *
   * @var double *cell_states.
   */
  double *cell_states;

  /**
   * The hidden state after each step.
   *
   * @var double *hidden_states.
   */
  double *hidden_states;

  /**
   * The gradient by the input of each step.
   *
   * @var double *d_inputs.
   */
  double *d_inputs;
};

/**
 * A cell.
 */
struct lstm_cell {

  /**
   * Its two sizes.
   *
   * @var struct lstm_cell_shape shape.
   */
  struct lstm_cell_shape shape;

  /**
   * Its layers as a single one, because all of them read the same: first the outputs of the forget
   * gate, and then those of the others, in the order of enum lstm_step_part.
   *
   * @var struct dense_layer *gates.
   */
  struct dense_layer *gates;

  /**
   * The gradient by the sums of the layers at one step, in the same order.
   *
   * @var double *d_sums.
   */
  double *d_sums;

  /**
   * The gradient by what the layers read at one step: the input, and behind it the hidden state
   * before the step.
   *
   * @var double *d_read.
   */
  double *d_read;

  /**
   * The cell state before the first step of the last sequence. The hidden state before it stands in
   * the reads of that step.
   *
   * @var double *first_cell_state.
   */
  double *first_cell_state;

  /**
   * On the way back, the gradient by the hidden state after the step that is next: dh.
   *
   * @var double *d_hidden_state.
   */
  double *d_hidden_state;

  /**
   * On the way back, the gradient by the cell state after the step that is next: dc.
   *
   * @var double *d_cell_state.
   */
  double *d_cell_state;

  /**
   * The memory for the steps.
   *
   * @var struct lstm_steps steps.
   */
  struct lstm_steps steps;

  /**
   * How many steps the last sequence has. 0 when there is none.
   *
   * @var size_t step_count.
   */
  size_t step_count;

  /**
   * True from a sequence that went forward until it went back.
   *
   * @var bool can_go_back.
   */
  bool can_go_back;
};

/**
 * What goes back through a cell, whose sizes and numbers have been looked at.
 */
struct lstm_way_back {

  /**
   * The gradient by the hidden state after each of the last steps, or NULL.
   *
   * @var const double *d_hidden_states.
   */
  const double *d_hidden_states;

  /**
   * How many steps d_hidden_states has a row for. The loss reads nothing of the steps before them.
   *
   * @var size_t read_count.
   */
  size_t read_count;

  /**
   * The gradient by the states after the last step, or NULL.
   *
   * @var const struct lstm_states *d_last_states.
   */
  const struct lstm_states *d_last_states;

  /**
   * True when somebody needs the gradient by the input.
   *
   * @var bool wants_d_inputs.
   */
  bool wants_d_inputs;
};

/**
 * Create a cell whose weights and biases are 0.
 *
 * @param const struct lstm_cell_shape *shape
 *   The two sizes, or NULL.
 * @param struct lstm_cell **cell_out
 *   Receives the cell, or NULL after a refusal.
 *
 * @return enum lstm_status
 *   LSTM_OK, LSTM_BAD_ARGUMENT, LSTM_TOO_LARGE, or LSTM_NO_MEMORY.
 */
enum lstm_status lstm_internal_cell_create_zeros(const struct lstm_cell_shape *shape, struct lstm_cell **cell_out);

/**
 * Draw the first weights of a cell, and open its forget gate.
 *
 * @param const struct lstm_cell *cell
 *   The cell, whose parameters are 0.
 * @param prng_uniform_function uniform
 *   The generator of the program.
 * @param void *context
 *   What the generator gets.
 *
 * @return enum lstm_status
 *   LSTM_OK, or LSTM_CALLBACK_FAILED.
 */
enum lstm_status lstm_internal_cell_draw(const struct lstm_cell *cell, prng_uniform_function uniform, void *context);

/**
 * Make room for a sequence. The steps of the last one are lost when there is not enough.
 *
 * @param struct lstm_cell *cell
 *   The cell.
 * @param size_t step_count
 *   How many steps the sequence has.
 *
 * @return enum lstm_status
 *   LSTM_OK, or LSTM_NO_MEMORY. The cell has the room from before then.
 */
enum lstm_status lstm_internal_cell_reserve(struct lstm_cell *cell, size_t step_count);

/**
 * Give the row of one part of a step.
 *
 * @param const struct lstm_cell *cell
 *   The cell.
 * @param enum lstm_step_part part
 *   The part.
 * @param size_t step
 *   The step, for which there is room.
 *
 * @return double*
 *   Its states_size numbers.
 */
double* lstm_internal_cell_get_part(const struct lstm_cell *cell, enum lstm_step_part part, size_t step);

/**
 * Find one of the layers of a cell.
 *
 * @param const struct lstm_cell *cell
 *   The cell.
 * @param size_t gate
 *   Its place in enum lstm_step_part, less than LSTM_GATE_COUNT.
 *
 * @return struct lstm_layer
 *   The layer.
 */
struct lstm_layer lstm_internal_cell_find_gate(const struct lstm_cell *cell, size_t gate);

/**
 * Find all four layers of a cell as a single one.
 *
 * @param const struct lstm_cell *cell
 *   The cell.
 *
 * @return struct lstm_layer
 *   The layer, with the outputs of all four.
 */
struct lstm_layer lstm_internal_cell_find_gates(const struct lstm_cell *cell);

/**
 * Set the gradient of a cell to 0.
 *
 * @param const struct lstm_cell *cell
 *   The cell, whose gradient is written.
 */
void lstm_internal_cell_clear_gradient(const struct lstm_cell *cell);

/**
 * Go back through the steps of the last sequence, and add to the gradient of the cell. Afterwards
 * d_hidden_state and d_cell_state of the cell are the gradient by the states before the first step.
 *
 * @param struct lstm_cell *cell
 *   The cell, after a sequence.
 * @param const struct lstm_way_back *way
 *   What goes back.
 */
void lstm_internal_cell_go_back(struct lstm_cell *cell, const struct lstm_way_back *way);

#endif // CELL_H
