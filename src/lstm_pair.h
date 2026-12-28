/**
 * @file lstm_pair.h
 * @brief What an encoder-decoder holds, and what its file asks of it: the rules for its two models, and
 *   how they become a pair.
 */

#ifndef LSTM_PAIR_H
#define LSTM_PAIR_H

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

/**
 * Check that two models can be a pair, and log the reason when they can't.
 *
 * @param const struct lstm_model_options *encoder
 *   The options of the encoder.
 * @param const struct lstm_model_options *decoder
 *   The options of the decoder.
 *
 * @return int
 *   0 when they can; otherwise 1. lstm_model_create() checks each of them alone.
 */
int lstm_internal_pair_check_options(const struct lstm_model_options *encoder, const struct lstm_model_options *decoder);

/**
 * Make a pair of two models that fit each other.
 *
 * @param struct lstm_model *encoder
 *   The encoder. The pair takes both models; they are freed when it can't be made.
 * @param struct lstm_model *decoder
 *   The decoder.
 *
 * @return struct lstm_pair*
 *   The pair, which lstm_pair_destroy() frees; otherwise NULL, when the memory is missing.
 */
struct lstm_pair* lstm_internal_pair_join(struct lstm_model *encoder, struct lstm_model *decoder);

#endif // LSTM_PAIR_H
