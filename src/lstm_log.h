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
 * @file lstm_log.h
 * @brief The refusals: every file logs through these functions why a call is refused or failed.
 */

#ifndef LSTM_LOG_H
#define LSTM_LOG_H

/**
 * Room for a message. A detail needs no more room than this, because the message is cut where it
 * is.
 */
#define LSTM_MESSAGE_SIZE 512

/**
 * What is wrong with an unknown kind of output, and with a learning rate that isn't allowed. A new
 * cell is refused for them, and so is a call that changes them, or uses them after the program has
 * changed them.
 */
#define LSTM_UNKNOWN_OUTPUT_REASON "The cell's kind of output isn't one of enum lstm_output."
#define LSTM_LEARNING_RATE_REASON "A cell's learning rate must be a finite number that isn't negative."

/**
 * What is wrong when the backward pass or a training gives no finite gradient.
 */
#define LSTM_GRADIENT_REASON "The gradient isn't finite. An input, an expected output or a weight may be too large."

/**
 * What is missing for the prediction of a model or a pair.
 */
#define LSTM_PREDICTION_MEMORY_REASON "There is no memory for a prediction."

/**
 * Log under the library's name why a call is refused, or why it failed.
 *
 * @param const char *reason
 *   The reason.
 */
void lstm_internal_log_refusal(const char *reason);

/**
 * Log the same with a detail behind it. A message that is too long says that its end is missing.
 *
 * @param const char *beginning
 *   The first words of the message.
 * @param const char *detail
 *   What stands behind them: a reason, or the name of a member.
 */
void lstm_internal_log_detail(const char *beginning, const char *detail);

/**
 * Log why a call is refused or failed, for a function whose answer is then 1.
 *
 * @param const char *reason
 *   The reason.
 *
 * @return int
 *   1, always.
 */
int lstm_internal_refuse(const char *reason);

#endif // LSTM_LOG_H
