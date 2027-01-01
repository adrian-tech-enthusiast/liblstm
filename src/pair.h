/*
  +----------------------------------------------------------------------+
  | Copyright 2024-2026 Adrián Morelos                                   |
  +----------------------------------------------------------------------+
  | This source file is subject to the Apache License 2.0 that is        |
  | bundled with this package in the file LICENSE, and is available      |
  | through the World Wide Web at                                        |
  | <https://www.apache.org/licenses/LICENSE-2.0>.                       |
  |                                                                      |
  | SPDX-License-Identifier: Apache-2.0                                  |
  +----------------------------------------------------------------------+
  | Author: Adrián Morelos <https://github.com/adrian-tech-enthusiast>   |
  +----------------------------------------------------------------------+
*/

/**
 * @file pair.h
 * @brief What a pair is made of.
 */

#ifndef PAIR_H
#define PAIR_H

#include <stddef.h>
#include "../include/lstm_cell.h"
#include "../include/lstm_pair.h"
#include "cell.h"
#include "model.h"

/**
 * How many blocks of parameters a pair has: those of its encoder, and those of its decoder with the
 * output.
 */
#define LSTM_PAIR_BLOCKS (LSTM_CELL_BLOCKS + LSTM_MODEL_BLOCKS)

/**
 * A pair.
 */
struct lstm_pair {

  /**
   * The cell that reads a question.
   *
   * @var struct lstm_cell *encoder.
   */
  struct lstm_cell *encoder;

  /**
   * The model that writes an answer. Its options have the number of classes twice, its own learning
   * rate, and the limit of both.
   *
   * @var struct lstm_model *decoder.
   */
  struct lstm_model *decoder;

  /**
   * The learning rate of the encoder.
   *
   * @var double encoder_rate.
   */
  double encoder_rate;

  /**
   * The states that go from the encoder to the decoder, and then from step to step of an answer.
   *
   * @var struct lstm_states states.
   */
  struct lstm_states states;

  /**
   * What the decoder reads: a row with class_count numbers for each step of an answer. NULL until
   * the first one.
   *
   * @var double *read_classes.
   */
  double *read_classes;

  /**
   * How many steps read_classes has room for.
   *
   * @var size_t step_capacity.
   */
  size_t step_capacity;
};

/**
 * Create a pair whose weights and biases are 0.
 *
 * @param const struct lstm_pair_options *options
 *   The options, or NULL.
 * @param struct lstm_pair **pair_out
 *   Receives the pair, or NULL after a refusal.
 *
 * @return enum lstm_status
 *   LSTM_OK, LSTM_BAD_ARGUMENT, LSTM_TOO_LARGE, or LSTM_NO_MEMORY.
 */
enum lstm_status lstm_internal_pair_create_zeros(const struct lstm_pair_options *options, struct lstm_pair **pair_out);

/**
 * Make room in a pair for a question and its answer.
 *
 * @param struct lstm_pair *pair
 *   The pair.
 * @param size_t question_steps
 *   How many steps the question has.
 * @param size_t answer_steps
 *   How many steps the answer has.
 *
 * @return enum lstm_status
 *   LSTM_OK, or LSTM_NO_MEMORY.
 */
enum lstm_status lstm_internal_pair_reserve(struct lstm_pair *pair, size_t question_steps, size_t answer_steps);

#endif // PAIR_H
