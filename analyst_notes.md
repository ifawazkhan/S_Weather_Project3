<!--
Day 4: write your team's interpretation here, then run `python run_pipeline.py` again.
The text appears in the "Analyst notes" section of outputs/report.html.
Use "## " for headings and "- " for bullet points. Text inside these comment markers is ignored.
-->

## Key findings
- The raw log (24,747 lines, 1-14 Nov 2026, 6 stations) was turned into a clean table of 12,096 rows (6 stations x 10-minute steps). Rule-based parsing (regex) gave an exact table; Drain log-template mining reached a grouping accuracy of 0.9995 on the same log, so an LLM was not needed.
- Cleaning fixed every data problem we found: 15 duplicate lines, impossible sentinel values set to missing, a stuck probe (12+ identical readings in a row) and missing 10-minute steps, with only short gaps filled.
- The z-score detector (baseline learned on 1-10 Nov only) flagged 1,033 anomalous readings in 52 episodes. Most are convective storms: heavy rain plus strong gusts, z up to 15.
- 12/11 05:30-07:10: a squall line crossed Singapore from Tuas to Changi in about 60 minutes (about 39 km/h). Every station was hit in order from west to east, which is why "a storm was already reported at a station to the west" is a useful warning signal.
- 14/11 05:00-23:50: a different kind of event. A high-pressure belt covered all six stations at once, with pressure and wind anomalies but no rain and only moderate z (about 5.4).

## Early-warning performance
- On the test days (11-14 Nov, never seen in training) the Random Forest warned 17 of 17 storm episodes, typically 30 minutes ahead.
- Per 10-minute reading at the chosen threshold of 0.30: precision 0.68, recall 0.94, F1 0.79, ROC-AUC 0.997. That is 51 correct warnings, 3 missed and 24 false alarms.
- The model beats both baselines: logistic regression (precision 0.35, 97 false alarms) and the hand rule "cloud cooling or lightning" (precision 0.24, recall 0.61).
- The alert service sent 41 alerts (22 early warnings, 19 anomaly alerts) after a cooldown; without the cooldown it would have sent 95. 17 of the 22 early warnings came true; 5 were false alarms (for example Tuas 11/11 14:10, which reached a phone in the live run).
- The strongest signals are satellite cloud-top temperature (importance 0.29) and how fast the cloud tops cool over 30 minutes (0.18). Removing the upstream (west station) feature lowered recall from 0.94 to 0.87.

## Recommendations
- Send early warnings to the people who need minutes to act: event and outdoor-work managers, ports and airport ground staff, and the operations duty officer. Send anomaly alerts to the duty officer only.
- Keep the threshold at 0.30. It was chosen on validation days 8-10 Nov, not on the test days. At 0.50 the model misses weak events (such as the 14/11 pressure belt, which scored only 0.35-0.44); a lower threshold doubles the false alarms.
- Keep the cooldown, so one storm does not send dozens of messages and people do not stop reading alerts (alert fatigue).
- Deliver by e-mail plus a chat app. Telegram worked free and immediately. WhatsApp needs an approved business account and message templates (the Twilio trial and the Meta test account both blocked free text).

## Limitations
- The z-score uses one mean per station and ignores the daily cycle: a normal hot afternoon looks less unusual than it is (35 C gives z of only about 2.7), and night-time values can be over-flagged. A baseline per station and per hour would fix this.
- The model is trained mostly on convective storms. Slow, island-wide events like the 14/11 pressure belt look different and are only weakly warned.
- The data covers only two weeks and six stations, and it is simulated training data. Before real use we would need months of data across monsoon seasons, monitoring for sensor drift, and testing against official forecasts.
- 30 minutes is a short lead time. Radar data would be needed to warn earlier.
- Secrets (Gmail App Password, bot token) are kept only in .env, which is never committed. A real service would use a secret manager.
