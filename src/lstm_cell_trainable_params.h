
#ifndef LSTM_CELL_TRAINABLE_PARAMS_H
#define LSTM_CELL_TRAINABLE_PARAMS_H

#include "../include/lstm.h"

/**
 * Create a new LSTM cell trainable parameters object.
 *
 * @param struct lstm_cell *cell
 *   The LSTM cell object to set weight and bias values.
 *
 * @return struct lstm_cell_trainable_params*
 *   The pointer to the lstm_cell_trainable_params object, otherwise NULL.
 */
struct lstm_cell_trainable_params *lstm_cell_trainable_params_create(struct lstm_cell *cell);

/**
 * Free the memory associated with an LSTM cell trainable params object.
 *
 * @param struct lstm_cell_trainable_params *params
 *   The object to be destroy.
 */
void lstm_cell_trainable_params_destroy(struct lstm_cell_trainable_params *params);

#endif // LSTM_CELL_TRAINABLE_PARAMS_H
