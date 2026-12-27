/**
 * @file lstm_log.c
 * @brief The refusals: hands the reason to liblogger, which does nothing until the program says where
 *   messages go.
 */

#include <stdio.h>
#include <logger.h>
#include "lstm_log.h"

/**
 * Room for a message with its detail. A detail that is too long loses its end.
 */
#define MESSAGE_SIZE 512

/** {@inheritdoc} */
void lstm_internal_log_refusal(const char *reason) {
  logger_log(LOGGER_ERROR, "lstm", reason, 0);
}

/** {@inheritdoc} */
void lstm_internal_log_detail(const char *beginning, const char *detail) {
  char message[MESSAGE_SIZE];
  // A message without its end still says what is wrong.
  (void)snprintf(message, sizeof(message), "%s: %s", beginning, detail);
  lstm_internal_log_refusal(message);
}

/** {@inheritdoc} */
int lstm_internal_refuse(const char *reason) {
  lstm_internal_log_refusal(reason);
  return 1;
}
