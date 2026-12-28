/**
 * @file lstm_model.h
 * @brief What a model holds, and what the pair and the files ask of it.
 */

#ifndef LSTM_MODEL_H
#define LSTM_MODEL_H

#include "../include/lstm.h"

/**
 * A model: the cell that does the work, and what the cell doesn't know.
 */
struct lstm_model {

  /**
   * The cell, with the model's weights. Its gradients hold the sum over the sequences of one update.
   *
   * @var struct lstm_cell *cell.
   */
  struct lstm_cell *cell;

  /**
   * The longest gradient of one update, or 0 for no limit.
   *
   * @var double gradient_limit.
   */
  double gradient_limit;
};

/**
 * Create a model whose weights and biases are zero, for a caller that sets them all.
 *
 * @param const struct lstm_model_options *options
 *   What it is like.
 *
 * @return struct lstm_model*
 *   The model, which lstm_model_destroy() frees; otherwise NULL, as lstm_model_create().
 */
struct lstm_model* lstm_internal_model_create_zeros(const struct lstm_model_options *options);

/**
 * Give the options of a model.
 *
 * @param const struct lstm_model *model
 *   The model.
 *
 * @return struct lstm_model_options
 *   The options it was created with.
 */
struct lstm_model_options lstm_internal_model_get_options(const struct lstm_model *model);

#endif // LSTM_MODEL_H
