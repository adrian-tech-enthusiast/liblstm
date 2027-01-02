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
 * @file lstm_status_codes.h
 * @brief How a call of liblstm ends, and what is wrong with a file that is refused. The other
 *   headers include this file.
 */

#ifndef LSTM_STATUS_CODES_H
#define LSTM_STATUS_CODES_H

#include <stddef.h>
#include <stdint.h>

/**
 * The size of the reason in struct lstm_error, with its closing zero byte.
 */
#define LSTM_REASON_SIZE 192

/**
 * The room for the sentence of an error, with its place: what lstm_error_text() writes.
 */
#define LSTM_ERROR_TEXT_SIZE 256

/**
 * Takes a file of every size, for lstm_model_open() and lstm_pair_open(). A limit of 0 is refused,
 * so this name has to be written.
 */
#define LSTM_NO_LIMIT SIZE_MAX

/**
 * How a call ended.
 */
enum lstm_status {

  /**
   * It worked.
   */
  LSTM_OK = 0,

  /**
   * The call is wrong: something is missing, an option is out of its range, or a matrix has
   * another number of rows or columns than it needs.
   */
  LSTM_BAD_ARGUMENT = 1,

  /**
   * There is not enough memory.
   */
  LSTM_NO_MEMORY = 2,

  /**
   * A number that the program gave is NaN or infinite.
   */
  LSTM_NOT_FINITE = 3,

  /**
   * An expected output isn't a probability where the model gives one, or the probabilities of the
   * classes of a step don't add up to 1.
   */
  LSTM_NO_PROBABILITY = 4,

  /**
   * All numbers of the program are finite, and an output, the loss, the gradient or a new weight
   * isn't. So the weights have become too large, and a lower learning rate can help.
   */
  LSTM_RESULT_NOT_FINITE = 5,

  /**
   * A count of the call or the sizes of a new model need a larger array than there can be, which
   * has PTRDIFF_MAX bytes at most; or a file is larger than the limit of the program. A count that
   * went below 0 is too large.
   */
  LSTM_TOO_LARGE = 6,

  /**
   * A file isn't the file of a whole model, or of a whole pair.
   */
  LSTM_WRONG_FORM = 7,

  /**
   * The system refused to read a file. The error has its number.
   */
  LSTM_READ_FAILED = 8,

  /**
   * The system refused to write a file, and an earlier one is as it was. The error has its number.
   * Or a stream didn't take a text.
   */
  LSTM_WRITE_FAILED = 9,

  /**
   * The generator of the program gave a number that isn't in [0, 1).
   */
  LSTM_CALLBACK_FAILED = 10,

  /**
   * A file is saved: it is complete and has its name. Only waiting until the name is on the disk
   * has failed, so after a power cut the earlier file can be there again. The error has the
   * system's number.
   */
  LSTM_NAME_NOT_SYNCED = 11,
};

/**
 * Why a file can't be opened or saved.
 */
struct lstm_error {

  /**
   * The status that the call gave.
   *
   * @var enum lstm_status status.
   */
  enum lstm_status status;

  /**
   * The line of the file, from 1. 0 when the reason has no place in the text, such as for a file
   * that isn't there, or for a matrix that doesn't fit the sizes of the model.
   *
   * @var size_t line.
   */
  size_t line;

  /**
   * The byte in that line, from 1. 0 when the line is 0.
   *
   * @var size_t column.
   */
  size_t column;

  /**
   * The number that the system gave for a read or a write that failed, or for a name that isn't on
   * the disk, as errno has it. 0 when the system refused nothing.
   *
   * @var int system_error.
   */
  int system_error;

  /**
   * The reason, without the place. One about a member of the file names it, such as "encoder: w_f:
   * the matrix doesn't fit the sizes in the file".
   *
   * @var char reason[LSTM_REASON_SIZE].
   */
  char reason[LSTM_REASON_SIZE];
};

/**
 * Give the sentence for a status, for a message of the program.
 *
 * @param enum lstm_status status
 *   The status.
 *
 * @return const char*
 *   The sentence, in English and with its point. It stays as long as the program. A number that is
 *   no status has a sentence too, so the answer is never NULL.
 */
const char* lstm_status_text(enum lstm_status status);

/**
 * Write the sentence of an error, with its place in front, for a message.
 *
 * It is for example "line 3, column 14: a comma or ] is expected here", or the reason alone when
 * it has no place. The reason of a file that the system refused has the words of the system. An
 * error without a refusal gives the empty text.
 *
 * @param const struct lstm_error *error
 *   The error. NULL gives the empty text.
 * @param char text_out[static LSTM_ERROR_TEXT_SIZE]
 *   Receives the sentence, which always fits and ends with a zero byte.
 */
void lstm_error_text(const struct lstm_error *error, char text_out[static LSTM_ERROR_TEXT_SIZE]);

#endif // LSTM_STATUS_CODES_H
