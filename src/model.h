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
 * @file model.h
 * @brief What a model is made of, and the steps of its training that a pair uses for its decoder
 *   too.
 */

#ifndef MODEL_H
#define MODEL_H

#include <stddef.h>
#include <dense.h>
#include <matrixmath.h>
#include "../include/lstm_model.h"
#include "cell.h"
#include "layer.h"

/**
 * How many blocks of parameters a model has: those of its cell, and those of its output.
 */
#define LSTM_MODEL_BLOCKS (LSTM_CELL_BLOCKS + LSTM_LAYER_BLOCKS)

/**
 * A model.
 */
struct lstm_model {

  /**
   * Its options, as they are now.
   *
   * @var struct lstm_model_options options.
   */
  struct lstm_model_options options;

  /**
   * The cell, which reads the sequence.
   *
   * @var struct lstm_cell *cell.
   */
  struct lstm_cell *cell;

  /**
   * The layer that turns the hidden state of a step into its raw output.
   *
   * @var struct dense_layer *output_layer.
   */
  struct dense_layer *output_layer;

  /**
   * How many steps the next four arrays have room for.
   *
   * @var size_t step_capacity.
   */
  size_t step_capacity;

  /**
   * The raw output of each step: what the output layer gives.
   *
   * @var double *raw_outputs.
   */
  double *raw_outputs;

  /**
   * The output of each step, as a program sees it.
   *
   * @var double *outputs.
   */
  double *outputs;

  /**
   * The gradient of the loss by the raw output, a row for each step of an expected output.
   *
   * @var double *d_outputs.
   */
  double *d_outputs;

  /**
   * The gradient of the loss by the hidden state, a row for each step of an expected output. It is
   * what the output layer hands back to the cell.
   *
   * @var double *d_hidden_states.
   */
  double *d_hidden_states;
};

/**
 * Create a model whose weights and biases are 0.
 *
 * @param const struct lstm_model_options *options
 *   The options, or NULL.
 * @param struct lstm_model **model_out
 *   Receives the model, or NULL after a refusal.
 *
 * @return enum lstm_status
 *   LSTM_OK, LSTM_BAD_ARGUMENT, LSTM_TOO_LARGE, or LSTM_NO_MEMORY.
 */
enum lstm_status lstm_internal_model_create_zeros(const struct lstm_model_options *options, struct lstm_model **model_out);

/**
 * Draw the first weights of a model.
 *
 * @param const struct lstm_model *model
 *   The model, whose parameters are 0.
 * @param prng_uniform_function uniform
 *   The generator of the program.
 * @param void *context
 *   What the generator gets.
 *
 * @return enum lstm_status
 *   LSTM_OK, or LSTM_CALLBACK_FAILED.
 */
enum lstm_status lstm_internal_model_draw(const struct lstm_model *model, prng_uniform_function uniform, void *context);

/**
 * Make room in a model for a sequence.
 *
 * @param struct lstm_model *model
 *   The model.
 * @param size_t step_count
 *   How many steps the sequence has.
 *
 * @return enum lstm_status
 *   LSTM_OK, or LSTM_NO_MEMORY. The model has the room from before then.
 */
enum lstm_status lstm_internal_model_reserve(struct lstm_model *model, size_t step_count);

/**
 * Run a sequence through a model. Its outputs then stand in the model.
 *
 * @param struct lstm_model *model
 *   The model.
 * @param const struct matrix *input
 *   The sequence, which is checked.
 * @param const struct lstm_states *first_states
 *   The states that it starts from, or NULL.
 * @param struct lstm_states *last_states
 *   Receives the states after it, or NULL. It can be the same object as first_states.
 *
 * @return enum lstm_status
 *   LSTM_OK, LSTM_RESULT_NOT_FINITE, or LSTM_NO_MEMORY.
 */
enum lstm_status lstm_internal_model_run(struct lstm_model *model, const struct matrix *input, const struct lstm_states *first_states, struct lstm_states *last_states);

/**
 * Compare the outputs of the last steps with the expected ones. The gradient by them then stands in
 * the model.
 *
 * @param const struct lstm_model *model
 *   The model, after a sequence.
 * @param const struct matrix *expected
 *   The expected outputs, a row for each of the last steps.
 *
 * @return double
 *   The mean loss of these steps, which may not be finite.
 */
double lstm_internal_model_compare(const struct lstm_model *model, const struct matrix *expected);

/**
 * Count the right answers among the outputs of the last steps.
 *
 * @param const struct lstm_model *model
 *   The model, after a sequence.
 * @param const struct matrix *expected
 *   The expected outputs, a row for each of the last steps.
 *
 * @return size_t
 *   How many are right. Numbers are neither right nor wrong, so for them the count says nothing.
 */
size_t lstm_internal_model_count_right(const struct lstm_model *model, const struct matrix *expected);

/**
 * Send the gradient that lstm_internal_model_compare() left back through a model, and add to the
 * gradient of its parameters.
 *
 * @param const struct lstm_model *model
 *   The model.
 * @param double share
 *   What the gradient is multiplied with: the share that one of the expected steps has.
 * @param size_t expected_count
 *   How many expected steps there were.
 */
void lstm_internal_model_go_back(const struct lstm_model *model, double share, size_t expected_count);

/**
 * Set the gradient of a model to 0.
 *
 * @param const struct lstm_model *model
 *   The model, whose gradient is written.
 */
void lstm_internal_model_clear_gradient(const struct lstm_model *model);

/**
 * Find the output layer of a model.
 *
 * @param const struct lstm_model *model
 *   The model.
 *
 * @return struct lstm_layer
 *   The layer.
 */
struct lstm_layer lstm_internal_model_find_output(const struct lstm_model *model);

#endif // MODEL_H
