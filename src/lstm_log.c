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
  (void)snprintf(message, sizeof(message), "%s: %s", beginning, detail);
  lstm_internal_log_refusal(message);
}
