#ifndef LSTM_CELL_TRAINABLE_PARAMS_H
#define LSTM_CELL_TRAINABLE_PARAMS_H

#include "../include/lstm.h"

/**
 * Create a new LSTM cell trainable parameters object with initial weights from
 * the caller's generator.
 *
 * @param struct lstm_cell *cell
 *   The LSTM cell object to set weight and bias values.
 * @param vector_uniform_function uniform
 *   The caller's generator for the initial weights: it returns a value in [0, 1), and keeps its state in the state argument. The caller owns the state, and the library never frees it.
 * @param void *state
 *   The caller's state for the generator.
 *
 * @return struct lstm_cell_trainable_params*
 *   The pointer to the lstm_cell_trainable_params object, otherwise NULL.
 */
struct lstm_cell_trainable_params *lstm_cell_trainable_params_create(struct lstm_cell *cell, vector_uniform_function uniform, void *state);

/**
 * Create a new LSTM cell trainable parameters object with zero weights and
 * biases, for starting gradients at zero and for loading stored values over.
 *
 * @param struct lstm_cell *cell
 *   The LSTM cell object to set weight and bias values.
 *
 * @return struct lstm_cell_trainable_params*
 *   The pointer to the lstm_cell_trainable_params object, otherwise NULL.
 */
struct lstm_cell_trainable_params *lstm_cell_trainable_params_create_zeros(struct lstm_cell *cell);

/**
 * Free the memory associated with an LSTM cell trainable params object.
 *
 * @param struct lstm_cell_trainable_params *params
 *   The object to be destroy.
 */
void lstm_cell_trainable_params_destroy(struct lstm_cell_trainable_params *params);

#endif // LSTM_CELL_TRAINABLE_PARAMS_H
