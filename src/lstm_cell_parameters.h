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
 * @file lstm_cell_parameters.h
 * @brief The weights and biases of a cell, or a gradient: their memory, their first values, and all
 *   of their numbers as ten lists, for what works on every one of them.
 */

#ifndef LSTM_CELL_PARAMETERS_H
#define LSTM_CELL_PARAMETERS_H

#include <stddef.h>
#include "../include/lstm.h"

/**
 * How many lists of numbers the layers have: the weights and the bias of each.
 */
#define LSTM_LIST_COUNT (2 * LSTM_LAYER_COUNT)

/**
 * The weights or the bias of one layer, as a plain list of numbers.
 */
struct lstm_number_list {

  /**
   * The numbers. They belong to the parameters.
   *
   * @var double *values.
   */
  double *values;

  /**
   * How many there are.
   *
   * @var size_t count.
   */
  size_t count;
};

/**
 * Create the parameters of a cell's sizes, all of them zero.
 *
 * @param const struct lstm_cell *cell
 *   The cell, whose sizes are set.
 *
 * @return struct lstm_cell_trainable_params*
 *   The parameters, which lstm_internal_parameters_destroy() frees; otherwise NULL, when the memory
 *   is missing.
 */
struct lstm_cell_trainable_params* lstm_internal_parameters_create(const struct lstm_cell *cell);

/**
 * Free parameters, also when only a part of them was created.
 *
 * @param struct lstm_cell_trainable_params *parameters
 *   The parameters, or NULL to do nothing.
 */
void lstm_internal_parameters_destroy(struct lstm_cell_trainable_params *parameters);

/**
 * Tell whether parameters are there with all of their layers. Those that are only set to zero
 * aren't.
 *
 * @param const struct lstm_cell_trainable_params *parameters
 *   The parameters, or NULL.
 *
 * @return int
 *   1 when every layer has its weights and its bias; otherwise 0.
 */
int lstm_internal_parameters_are_complete(const struct lstm_cell_trainable_params *parameters);

/**
 * Give the parameters the values that a new cell starts with, as lstm_cell_create() describes them.
 *
 * @param struct lstm_cell_trainable_params *parameters
 *   The parameters, all of them zero.
 * @param vector_uniform_function uniform
 *   The caller's generator, which isn't NULL.
 * @param void *state
 *   The caller's state for the generator.
 *
 * @return int
 *   0 on success; otherwise 1, when the generator gives a number outside of [0, 1), and the reason
 *   is logged.
 */
int lstm_internal_parameters_draw(struct lstm_cell_trainable_params *parameters, vector_uniform_function uniform, void *state);

/**
 * Give one list of the parameters' numbers.
 *
 * @param const struct lstm_cell_trainable_params *parameters
 *   The parameters.
 * @param int index
 *   Which one, from 0 to LSTM_LIST_COUNT - 1: the weights of the first layer, its bias, the weights
 *   of the second one, and so on.
 *
 * @return struct lstm_number_list
 *   The list.
 */
struct lstm_number_list lstm_internal_parameters_list(const struct lstm_cell_trainable_params *parameters, int index);

/**
 * Tell whether every number is finite.
 *
 * @param const struct lstm_cell_trainable_params *parameters
 *   The parameters.
 *
 * @return int
 *   1 when it is; 0 when one is infinite or not a number.
 */
int lstm_internal_parameters_are_finite(const struct lstm_cell_trainable_params *parameters);

/**
 * Set every number to zero.
 *
 * @param const struct lstm_cell_trainable_params *parameters
 *   The parameters. The struct itself stays as it is, and only the numbers of its layers are
 *   written.
 */
void lstm_internal_parameters_clear(const struct lstm_cell_trainable_params *parameters);

#endif // LSTM_CELL_PARAMETERS_H
