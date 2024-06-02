
#ifndef LSTM_CELL_TRAINABLE_PARAMS_H
#define LSTM_CELL_TRAINABLE_PARAMS_H

#include "../include/lstm.h"

/**
 * Create a new LSTM cell trainable parameters object.
 *
 * @param struct LSTMCell *cell
 *   The LSTM cell object to set weight and bias values.
 * @param const long double default_value
 *   The default value to set in weights and bias.
 *
 * @return struct LSTMCellTrainableParams*
 *   The pointer to the LSTMCellTrainableParams object, otherwise NULL.
 */
struct LSTMCellTrainableParams *lstm_cell_trainable_params_create(struct LSTMCell *cell, const long double default_value);

/**
 * Free the memory associated with an LSTM cell trainable params object.
 *
 * @param struct LSTMCellTrainableParams *params
 *   The object to be destroy.
 */
void lstm_cell_trainable_params_destroy(struct LSTMCellTrainableParams *params);

/**
 * Set the given value in all the weight and bias of the given LSTM cell trainable params object.
 *
 * @param struct LSTMCellTrainableParams *params
 *   The LSTM cell trainable parameters object to set values.
 * @param const long double value
 *   The value to set in weights and bias.
 */
void lstm_cell_trainable_params_set_values(struct LSTMCellTrainableParams *params, const long double value);

/**
 * Prints the given LSTM cell trainable parameters.
 *
 * @param struct LSTMCellTrainableParams *params
 *   The LSTM Cell trainable params object to print.
 */
void lstm_cell_trainable_params_print(const struct LSTMCellTrainableParams *params);

#endif // LSTM_CELL_TRAINABLE_PARAMS_H
