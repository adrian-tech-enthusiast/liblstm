#ifndef LSTM_MODEL_INTERNAL_H
#define LSTM_MODEL_INTERNAL_H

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

#endif // LSTM_MODEL_INTERNAL_H
