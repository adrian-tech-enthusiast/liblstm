#ifndef LSTM_LOG_H
#define LSTM_LOG_H

/**
 * Log under the library's name why a call is refused, or why it failed.
 *
 * @param const char *reason
 *   The reason.
 */
void lstm_internal_log_refusal(const char *reason);

/**
 * Log the same with a detail behind it.
 *
 * @param const char *beginning
 *   The first words of the message.
 * @param const char *detail
 *   What stands behind them: a reason, or the name of a member.
 */
void lstm_internal_log_detail(const char *beginning, const char *detail);

#endif // LSTM_LOG_H
