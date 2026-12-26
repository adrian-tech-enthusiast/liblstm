#ifndef LSTM_CELL_INTERNAL_H
#define LSTM_CELL_INTERNAL_H

#include "../include/lstm.h"

/**
 * Create a new LSTM cell object with zero weights and biases.
 *
 * Used when reading a stored cell: the stored values are loaded over the
 * zeros, so no generator is needed to build the cell.
 *
 * @param int units
 *   The number of units, or time steps.
 * @param int input_size
 *   The vector/array size for the input.
 * @param int output_size
 *   The vector/array size for the output.
 * @param int states_size
 *   The vector/array size for both the hidden state and cell state.
 * @param double learning_rate
 *   The learning rate.
 *
 * @return struct lstm_cell*
 *   The pointer to the lstm_cell object, otherwise NULL.
 */
struct lstm_cell *lstm_cell_create_zeros(int units, int input_size, int output_size, int states_size, double learning_rate);

#endif // LSTM_CELL_INTERNAL_H
