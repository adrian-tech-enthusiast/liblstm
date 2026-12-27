#ifndef LSTM_CELL_PARAMETERS_H
#define LSTM_CELL_PARAMETERS_H

#include <stddef.h>
#include "../include/lstm.h"

/**
 * How many blocks of numbers the parameters have: five matrices, each with its bias.
 */
#define LSTM_LIST_COUNT 10

/**
 * One matrix or one bias of the parameters, as a plain list of numbers. What works on every weight goes
 * through these blocks, and needs no line for each gate.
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
 *   The parameters, which lstm_internal_parameters_destroy() frees; otherwise NULL, when the memory is
 *   missing.
 */
struct lstm_cell_trainable_params *lstm_internal_parameters_create(const struct lstm_cell *cell);

/**
 * Give the parameters the values that a new cell starts with, as lstm_cell_create() describes them.
 *
 * @param struct lstm_cell_trainable_params *params
 *   The parameters.
 * @param vector_uniform_function uniform
 *   The caller's generator, which isn't NULL.
 * @param void *state
 *   The caller's state for the generator.
 */
void lstm_internal_parameters_draw(struct lstm_cell_trainable_params *params, vector_uniform_function uniform, void *state);

/**
 * Give one block of the parameters.
 *
 * @param const struct lstm_cell_trainable_params *params
 *   The parameters.
 * @param int index
 *   Which one, from 0 to LSTM_LIST_COUNT - 1, in the order of the struct: w_f, b_f, w_i,
 *   and so on.
 *
 * @return struct lstm_number_list
 *   The block.
 */
struct lstm_number_list lstm_internal_parameters_list(const struct lstm_cell_trainable_params *params, int index);

/**
 * Set every value to zero.
 *
 * @param struct lstm_cell_trainable_params *params
 *   The parameters.
 */
void lstm_internal_parameters_clear(struct lstm_cell_trainable_params *params);

/**
 * Free parameters, also when only a part of them was created.
 *
 * @param struct lstm_cell_trainable_params *params
 *   The parameters, or NULL to do nothing.
 */
void lstm_internal_parameters_destroy(struct lstm_cell_trainable_params *params);

#endif // LSTM_CELL_PARAMETERS_H
