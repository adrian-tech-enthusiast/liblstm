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
 * @file status_codes.c
 * @brief The sentence of each status, and the one of an error.
 */

#include <str_copy.h>
#include <str_rule_exceptions.h>
#include "../include/lstm_status_codes.h"

/** {@inheritdoc} */
const char* lstm_status_text(enum lstm_status status) {
  switch (status) {
    case LSTM_OK:
      return "It worked.";
    case LSTM_BAD_ARGUMENT:
      return "The call is wrong: something is missing, an option is out of its range, or a matrix has another size than it needs.";
    case LSTM_NO_MEMORY:
      return "There is not enough memory.";
    case LSTM_NOT_FINITE:
      return "A number that the program gave is NaN or infinite.";
    case LSTM_NO_PROBABILITY:
      return "An expected output isn't a probability, or the probabilities of the classes of a step don't add up to 1.";
    case LSTM_RESULT_NOT_FINITE:
      return "An output, the loss, the gradient or a new weight isn't finite. A lower learning rate can help.";
    case LSTM_TOO_LARGE:
      return "The sizes need more numbers than a size_t can count, or a file is larger than its limit.";
    case LSTM_WRONG_FORM:
      return "The file isn't the file of a whole model, or of a whole pair.";
    case LSTM_READ_FAILED:
      return "The system refused to read a file.";
    case LSTM_WRITE_FAILED:
      return "The system refused to write a file, or a stream didn't take a text.";
    case LSTM_CALLBACK_FAILED:
      return "The generator of the program gave a number that isn't 0 or more and less than 1.";
    case LSTM_NAME_NOT_SYNCED:
      return "The file is written, and its name may not be on the disk.";
    default:
      return "This number is no status of liblstm.";
  }
}

/** {@inheritdoc} */
void lstm_error_text(const struct lstm_error *error, char text_out[static LSTM_ERROR_TEXT_SIZE]) {
  if (error == NULL) {
    text_out[0] = '\0';
    return;
  }
  if (error->line == 0) {
    str_copy_text_into(error->reason, text_out, LSTM_ERROR_TEXT_SIZE);
    return;
  }
  str_format_text(text_out, LSTM_ERROR_TEXT_SIZE, "line %zu, column %zu: %s", error->line, error->column, error->reason); // The longest reason fits behind the two largest numbers.
}
