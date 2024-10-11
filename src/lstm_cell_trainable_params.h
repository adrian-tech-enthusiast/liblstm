
#ifndef LSTM_CELL_TRAINABLE_PARAMS_H
#define LSTM_CELL_TRAINABLE_PARAMS_H

#include "../include/lstm.h"

/**
 * Create a new LSTM cell trainable parameters object.
 *
 * @param struct LSTMCell *cell
 *   The LSTM cell object to set weight and bias values.
 *
 * @return struct LSTMCellTrainableParams*
 *   The pointer to the LSTMCellTrainableParams object, otherwise NULL.
 */
struct LSTMCellTrainableParams *lstm_cell_trainable_params_create(struct LSTMCell *cell);

/**
 * Free the memory associated with an LSTM cell trainable params object.
 *
 * @param struct LSTMCellTrainableParams *params
 *   The object to be destroy.
 */
void lstm_cell_trainable_params_destroy(struct LSTMCellTrainableParams *params);

/**
 * Prints the given LSTM cell trainable parameters.
 *
 * @param struct LSTMCellTrainableParams *params
 *   The LSTM Cell trainable params object to print.
 */
void lstm_cell_trainable_params_print(const struct LSTMCellTrainableParams *params);

#endif // LSTM_CELL_TRAINABLE_PARAMS_H
