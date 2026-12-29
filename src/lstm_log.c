/**
 * @file lstm_log.c
 * @brief The refusals: hands the reason to liblogger, which does nothing until the program says
 *   where messages go.
 */

#include <stdio.h>
#include <logger.h>
#include "lstm_log.h"

/**
 * Who speaks in each message.
 */
#define LOG_SOURCE "lstm"

/** {@inheritdoc} */
void lstm_internal_log_refusal(const char *reason) {
  logger_log(LOGGER_ERROR, LOG_SOURCE, reason);
}

/** {@inheritdoc} */
void lstm_internal_log_detail(const char *beginning, const char *detail) {
  char message[LSTM_MESSAGE_SIZE];
  int length = snprintf(message, sizeof(message), "%s: %s", beginning, detail);
  logger_log_formatted(LOGGER_ERROR, LOG_SOURCE, message, length);
}

/** {@inheritdoc} */
int lstm_internal_refuse(const char *reason) {
  lstm_internal_log_refusal(reason);
  return 1;
}
