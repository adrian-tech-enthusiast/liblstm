#ifndef LSTM_PAIR_INTERNAL_H
#define LSTM_PAIR_INTERNAL_H

#include "../include/lstm.h"

/**
 * A pair: the two models, and the memory for one input.
 */
struct lstm_pair {

  /**
   * The model that reads the question.
   *
   * @var struct lstm_model *encoder.
   */
  struct lstm_model *encoder;

  /**
   * The model that writes the answer. It starts from the encoder's last states.
   *
   * @var struct lstm_model *decoder.
   */
  struct lstm_model *decoder;

  /**
   * What the decoder reads at one step: zeros at the first one, and then the class before, as a 1 among
   * zeros.
   *
   * @var struct vector *class_input.
   */
  struct vector *class_input;
};

#endif // LSTM_PAIR_INTERNAL_H
