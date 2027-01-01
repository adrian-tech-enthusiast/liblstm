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
 * @file lstm_example.h
 * @brief What a model and a pair learn from, and how well they do it. lstm_model.h and lstm_pair.h
 *   include this file.
 */

#ifndef LSTM_EXAMPLE_H
#define LSTM_EXAMPLE_H

#include <matrixmath.h>

/**
 * A sequence with its right answer. Each row of a matrix is a step, and the first row the first
 * step. Both matrices belong to the program, and no call changes them.
 *
 * The two have names, because a model that has as many inputs as outputs could learn the wrong
 * question when they change places.
 */
struct lstm_example {

  /**
   * The sequence: at least one row, a column for each input, and finite numbers only.
   *
   * @var const struct matrix *input.
   */
  const struct matrix *input;

  /**
   * The right answer: at least one row, and a column for each output.
   *
   * For a model, its rows belong to the last steps of the sequence. So one row is the answer at the
   * end, and as many rows as the input has are an answer at every step. For a pair, it is the
   * answer to a question, and can be longer or shorter than that.
   *
   * @var const struct matrix *expected.
   */
  const struct matrix *expected;
};

/**
 * How well a model or a pair does on some examples.
 */
struct lstm_measure {

  /**
   * The mean loss of the examples. The loss of an example is the mean over the rows of its expected
   * output, so a long answer counts as much as a short one.
   *
   * With classes, exp(loss) is the perplexity when all answers have the same length: from how many
   * classes a model that only guesses would choose.
   *
   * @var double loss.
   */
  double loss;

  /**
   * The share of right answers, from 0 to 1, of all rows of all examples together.
   *
   * A row with classes is one answer. It is right when the likeliest class is the expected one. In
   * a row with a yes or no, each output is an answer. It is right when it is on the same side of
   * 0.5 as the expected one.
   *
   * It is NaN for a model that gives numbers. Whether a number is near enough, only the program
   * knows, and lstm_model_predict() gives it the numbers.
   *
   * @var double right_share.
   */
  double right_share;
};

#endif // LSTM_EXAMPLE_H
