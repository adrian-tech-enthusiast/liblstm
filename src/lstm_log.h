/**
 * @file lstm_log.h
 * @brief The refusals: every file logs through these functions why a call is refused or failed.
 */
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
