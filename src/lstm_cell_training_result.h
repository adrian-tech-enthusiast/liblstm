#ifndef LSTM_CELL_TRAINING_RESULT_H
#define LSTM_CELL_TRAINING_RESULT_H

#include "../include/lstm.h"

/**
 * Create a new LSTM cell training result object.
 *
 * @param long double loss
 *   The loss value after training.
 * @param long double perplexity
 *   The perplexity after training.
 * @param long double accuracy
 *   The accuracy after training.
 *
 * @return struct lstm_cell_training_result*
 *   The pointer to the lstm_cell_training_result object, otherwise NULL.
 */
struct lstm_cell_training_result *lstm_cell_training_result_create(long double loss, long double perplexity, long double accuracy);

/**
 * Compute the LSTM cell training result.
 *
 * @param struct lstm_cell *cell
 *   The LSTM cell object.
 * @param struct vector **outputs
 *   The expected outputs during the batch training.
 *
 * @return struct lstm_cell_training_result*
 *   The pointer to the lstm_cell_training_result object, otherwise NULL.
 */
struct lstm_cell_training_result *lstm_cell_training_result_compute(struct lstm_cell *cell, struct vector **outputs);

#endif // LSTM_CELL_TRAINING_RESULT_H
