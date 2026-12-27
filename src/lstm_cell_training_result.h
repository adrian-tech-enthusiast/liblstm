#ifndef LSTM_CELL_TRAINING_RESULT_H
#define LSTM_CELL_TRAINING_RESULT_H

#include "../include/lstm.h"

/**
 * Create a training result, all of whose numbers are 0.
 *
 * @return struct lstm_cell_training_result*
 *   The result, which lstm_cell_training_result_destroy() frees; otherwise NULL, when the memory is
 *   missing.
 */
struct lstm_cell_training_result *lstm_internal_training_result_create(void);

#endif // LSTM_CELL_TRAINING_RESULT_H
