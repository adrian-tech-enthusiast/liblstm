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
 * @file lstm_cell.h
 * @brief The cell of an LSTM alone, for a program that builds something new: several cells one
 *   above the other, one that reads backward, or one in front of another kind of layer.
 *   lstm_model.h and lstm_pair.h are built with these functions, and are enough for most programs.
 *
 * A cell reads a sequence, a row of numbers for each step, and gives its hidden state after each
 * step. It has no output layer, no loss and no training of its own: a layer such as the one of
 * libdense reads the hidden states, and an optimizer such as libadamw changes the parameters that
 * lstm_cell_list_parameters() lists.
 *
 * With x = [input, h], the input followed by the hidden state before the step, a step computes:
 *
 *   f = sigmoid(Wf * x + bf)        i = sigmoid(Wi * x + bi)
 *   g = tanh(Wg * x + bg)           o = sigmoid(Wo * x + bo)
 *   c = f * (the c before) + i * g  h = o * tanh(c)
 *
 * f, i and o are the forget gate, the input gate and the output gate, g is the candidate for the
 * memory, c the cell state, and h the hidden state. Hochreiter and Schmidhuber have the cell state
 * with its input gate and its output gate, and Gers, Schmidhuber and Cummins the forget gate. The
 * gradient goes back through every step and every gate, where the paper of 1997 cuts it off at the
 * gates.
 *
 * A cell works in memory of its own. So two threads must not use the same cell at the same time.
 *
 * @see https://doi.org/10.1162/neco.1997.9.8.1735
 *   Hochreiter, S. and Schmidhuber, J. (1997). Long Short-Term Memory. Neural Computation 9(8),
 *   1735-1780.
 * @see https://doi.org/10.1162/089976600300015015
 *   Gers, F. A., Schmidhuber, J. and Cummins, F. (2000). Learning to Forget: Continual Prediction
 *   with LSTM. Neural Computation 12(10), 2451-2471.
 */

#ifndef LSTM_CELL_H
#define LSTM_CELL_H

#include <stddef.h>
#include <stdio.h>
#include <matrixmath.h>
#include <parameter.h>
#include <prng.h>
#include "lstm_status_codes.h"

/**
 * A cell. lstm_cell_create() makes one, and lstm_cell_destroy() frees it.
 */
struct lstm_cell;

/**
 * The two sizes of a cell. They have names, because two numbers side by side could change places.
 */
struct lstm_cell_shape {

  /**
   * How many numbers each step of a sequence has, at least 1.
   *
   * @var size_t input_size.
   */
  size_t input_size;

  /**
   * How many numbers the hidden state has, and the cell state, at least 1.
   *
   * @var size_t states_size.
   */
  size_t states_size;
};

/**
 * The two states that a cell takes from step to step, or the gradient by each of them. The program
 * creates both vectors, with states_size numbers each, and frees them. A new vector holds zeros,
 * and with those a sequence starts without a memory.
 */
struct lstm_states {

  /**
   * The hidden state, h.
   *
   * @var struct vector *hidden_state.
   */
  struct vector *hidden_state;

  /**
   * The cell state, c.
   *
   * @var struct vector *cell_state.
   */
  struct vector *cell_state;
};

/**
 * What a cell computes at each step, in the order of the formulas.
 */
enum lstm_step_part {

  /**
   * The forget gate, f: how much of the cell state stays.
   */
  LSTM_STEP_FORGET_GATE = 0,

  /**
   * The input gate, i: how much of the candidate goes into the cell state.
   */
  LSTM_STEP_INPUT_GATE = 1,

  /**
   * The candidate, g.
   */
  LSTM_STEP_CANDIDATE = 2,

  /**
   * The output gate, o: how much of the cell state shows in the hidden state.
   */
  LSTM_STEP_OUTPUT_GATE = 3,

  /**
   * The cell state after the step, c.
   */
  LSTM_STEP_CELL_STATE = 4,

  /**
   * The hidden state after the step, h.
   */
  LSTM_STEP_HIDDEN_STATE = 5,
};

/**
 * Create a cell with random weights. They are drawn as lstm_model_create() draws them, for the
 * forget gate, the input gate, the candidate and the output gate, in this order. The bias of the
 * forget gate is 1, and the others are 0.
 *
 * @param const struct lstm_cell_shape *shape
 *   The two sizes.
 * @param prng_uniform_function uniform
 *   The generator of the program, as for lstm_model_create().
 * @param void *context
 *   What the generator gets. It may be NULL when the generator needs nothing.
 * @param struct lstm_cell **cell_out
 *   Receives the cell, which lstm_cell_destroy() frees, or NULL after a refusal.
 *
 * @return enum lstm_status
 *   LSTM_OK, or why there is no cell: LSTM_BAD_ARGUMENT, LSTM_TOO_LARGE, LSTM_NO_MEMORY, or
 *   LSTM_CALLBACK_FAILED.
 */
enum lstm_status lstm_cell_create(const struct lstm_cell_shape *shape, prng_uniform_function uniform, void *context, struct lstm_cell **cell_out);

/**
 * Free a cell, and set the pointer of the program to NULL.
 *
 * @param struct lstm_cell **cell
 *   The address of the pointer. NULL is allowed, and so is a pointer that is NULL: nothing happens
 *   then.
 */
void lstm_cell_destroy(struct lstm_cell **cell);

/**
 * Give the two sizes of a cell.
 *
 * @param const struct lstm_cell *cell
 *   The cell.
 *
 * @return struct lstm_cell_shape
 *   The sizes. Both are 0 without a cell.
 */
struct lstm_cell_shape lstm_cell_shape(const struct lstm_cell *cell);

/**
 * List the weights and the biases of a cell, each with its gradient: "forget gate, weight", "forget
 * gate, bias", and the same for the "input gate", the "candidate" and the "output gate".
 *
 * The weights of a gate are states_size rows, one after the other. A row has a weight for each
 * input, and then one for each number of the hidden state.
 *
 * @param struct lstm_cell *cell
 *   The cell. It isn't const, because whoever has the list can change its values.
 * @param struct parameter_block *blocks_out
 *   Receives the blocks. NULL, with the room 0, asks only how many there are.
 * @param size_t room
 *   How many blocks the array has room for.
 *
 * @return size_t
 *   How many blocks the list has: 8. It is 0, and the array stays as it is, without a cell and for
 *   an array that is too small.
 */
size_t lstm_cell_list_parameters(struct lstm_cell *cell, struct parameter_block *blocks_out, size_t room);

/**
 * What goes forward through a cell, and what comes out.
 */
struct lstm_forward_pass {

  /**
   * The sequence: a row for each step with input_size finite numbers, at least one row.
   *
   * @var const struct matrix *input.
   */
  const struct matrix *input;

  /**
   * The states that the sequence starts from, which are finite. NULL starts without a memory: both
   * are 0.
   *
   * @var const struct lstm_states *first_states.
   */
  const struct lstm_states *first_states;

  /**
   * Receives the states after the last step. NULL skips them. It may be the same object as
   * first_states, for a long sequence that goes through in pieces: each piece starts then from
   * where the one before it ended.
   *
   * @var struct lstm_states *last_states.
   */
  struct lstm_states *last_states;

  /**
   * Receives the hidden state after each step: a matrix with as many rows as the input and
   * states_size columns. It may be the input itself when that has the same size. NULL skips it, for
   * a program that needs only the last states.
   *
   * @var struct matrix *hidden_states.
   */
  struct matrix *hidden_states;
};

/**
 * Send a sequence forward through a cell. The cell keeps what it computes at each step, for
 * lstm_cell_backward() and lstm_cell_view_step(), until the next sequence.
 *
 * @param struct lstm_cell *cell
 *   The cell. It takes memory for a sequence that is longer than all before it.
 * @param const struct lstm_forward_pass *pass
 *   The sequence, the states, and the place for the hidden states.
 *
 * @return enum lstm_status
 *   LSTM_OK, LSTM_BAD_ARGUMENT, LSTM_NOT_FINITE for the input or a state, LSTM_RESULT_NOT_FINITE
 *   for a hidden state or a cell state, or LSTM_NO_MEMORY. After a refusal, all states and the
 *   place for the hidden states are as they were, and the cell holds no sequence.
 */
enum lstm_status lstm_cell_forward(struct lstm_cell *cell, const struct lstm_forward_pass *pass);

/**
 * What goes back through a cell, and what comes out. d_ stands for the gradient of the loss with
 * respect to what follows. At least one of d_hidden_states and d_last_states is there.
 */
struct lstm_backward_pass {

  /**
   * The gradient by the hidden state after each step, as far as the loss reads it there: a matrix
   * with a row for each step and states_size columns. A step that nothing reads has a row of zeros.
   * NULL says that no step is read, for an encoder.
   *
   * @var const struct matrix *d_hidden_states.
   */
  const struct matrix *d_hidden_states;

  /**
   * The gradient by the two states after the last step, from what comes after this sequence. NULL
   * says that nothing comes after it.
   *
   * @var const struct lstm_states *d_last_states.
   */
  const struct lstm_states *d_last_states;

  /**
   * Receives the gradient by the two states before the first step, for what comes before this
   * sequence. NULL skips it. It may be the same object as d_last_states, for a gradient that goes
   * back through several cells, one after the other.
   *
   * @var struct lstm_states *d_first_states.
   */
  struct lstm_states *d_first_states;

  /**
   * Receives the gradient by the input, a matrix of its size, for a layer below this one. NULL
   * skips it.
   *
   * @var struct matrix *d_input.
   */
  struct matrix *d_input;
};

/**
 * Send the gradient of the loss back through the steps of the last sequence, from the last step to
 * the first one. This is backpropagation through time.
 *
 * The gradient of each weight and each bias is their sum over the steps. What was there before is
 * lost. lstm_cell_list_parameters() gives the way to them.
 *
 * A sequence goes back once. After that the weights usually change, and its steps belong to the old
 * ones.
 *
 * @param struct lstm_cell *cell
 *   The cell, after lstm_cell_forward().
 * @param const struct lstm_backward_pass *pass
 *   The gradients that go in, and the places for those that come out.
 *
 * @return enum lstm_status
 *   LSTM_OK, LSTM_BAD_ARGUMENT, also for a cell without a sequence that can go back,
 *   LSTM_NOT_FINITE for a gradient that goes in, or LSTM_RESULT_NOT_FINITE for one that comes out.
 *   After a refusal the places for what comes out are as they were.
 */
enum lstm_status lstm_cell_backward(struct lstm_cell *cell, const struct lstm_backward_pass *pass);

/**
 * Look at one part of a step, such as at the forget gate, to see what a cell remembers.
 *
 * @param const struct lstm_cell *cell
 *   The cell, after lstm_cell_forward().
 * @param enum lstm_step_part part
 *   Which part.
 * @param size_t step
 *   Which step of the last sequence, from 0.
 *
 * @return const double*
 *   The states_size numbers of it. They belong to the cell, and stay until its next sequence, so a
 *   sequence that reads them needs a copy. NULL when there is no such part or step.
 */
const double* lstm_cell_view_step(const struct lstm_cell *cell, enum lstm_step_part part, size_t step);

/**
 * Write a cell as text, for a reader: its sizes, and the weights and the bias of each gate.
 *
 * @param const struct lstm_cell *cell
 *   The cell.
 * @param FILE *stream
 *   The stream, such as stdout.
 *
 * @return enum lstm_status
 *   LSTM_OK, LSTM_BAD_ARGUMENT, or LSTM_WRITE_FAILED when the stream doesn't take the text. A part
 *   of it can be there then.
 */
enum lstm_status lstm_cell_write_text(const struct lstm_cell *cell, FILE *stream);

#endif // LSTM_CELL_H
