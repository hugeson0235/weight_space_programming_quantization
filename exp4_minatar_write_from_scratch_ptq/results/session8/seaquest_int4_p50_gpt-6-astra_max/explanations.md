
## turn 1

I’ll first separate the surviving control logic from features that rounding disconnected. The weights suggest row-position detectors, diver detectors, danger detectors, and an oxygen/diver gate, but several of those features have no surviving downstream connections. I’ll inspect that structure and then use practice traces to see which failures it actually causes. I’ll test small, interpretable repairs at several strengths and keep checkpoints only when paired episode results support them.


I’ll first separate the surviving control logic from features that rounding disconnected. The weights suggest row-position detectors, diver detectors, danger detectors, and an oxygen/diver gate, but several of those features have no surviving downstream connections. I’ll inspect that structure and then use practice traces to see which failures it actually causes. I’ll test small, interpretable repairs at several strengths and keep checkpoints only when paired episode results support them.

## turn 2

Nothing has run yet, so the network is still unchanged. I’ll begin with a structural inspection and record the hypotheses before testing them. The main suspects are disconnected diver features and altered thresholds in the competing fire, up, and down gates.

## turn 3

The inspection confirms that all seven diver detectors and all seven left-side danger detectors are disconnected from the second layer. The network also has no surviving connections to left or right, though that alone does not prove horizontal movement was important to the original policy. I’ll now measure the unchanged network and inspect its traces, especially whether it ignores divers, stays in one row, or fails to surface. Those observations will determine which repair to test first.

## turn 4

The baseline mostly fires: 96.7% of actions, with a mean score of 2.30. That fits the disconnected-feature hypothesis, but the long mean episode length means I should check for another failure, such as getting stranded at the surface. I’ll inspect the saved traces and terminal states before changing weights. A useful repair should restore purposeful movement, not merely reduce firing indiscriminately.

## turn 5

The saved files contain the first four episodes, including observations and action probabilities, so they can distinguish a policy failure from unlucky collisions. I’ll summarize row changes, visible divers, oxygen-gauge cells, and terminal situations rather than dump entire grids. In particular, I want to know whether a diver changes the action distribution at all and whether firing remains dominant when movement is needed. This will give us concrete states for controlled activation probes.

## turn 6

All four inspected episodes ended after roughly 200 steps with an empty oxygen gauge; divers passed nearby without changing the policy’s preference for fire. The traces also show only about a 0.4% chance of moving down in an ordinary safe row. I’ll probe matched synthetic states to measure the action gates directly, including divers above and below, nearby danger, and the low-oxygen signal. If diver placement leaves the outputs identical while changing the diver units, that will causally localize the broken pathway.

## turn 7

The probes confirm that moving a diver above, below, or into the current row does not change the original action probabilities. They also expose a second problem: even with a safe destination, the down gate competes poorly with fire, while the oxygen signal only weakly promotes ascent from row 2. I’ll inspect the saved hidden activations and logits to quantify those margins. Then I can reconnect diver information without merely driving already-saturated gates harder.

## turn 8

The repair needs two parts: restore a directional diver signal and put the movement gates in a range where that signal can affect the choice. I’ll reconnect each row’s up/down gate to divers in the corresponding direction, with an opposing current-row signal so the submarine waits to collect a diver. I’ll also lower the ordinary down gates’ row drive by one integer step and use one spare second-layer unit for small, action-specific logit offsets; the fixed output-bias grid is too coarse for those offsets. The prediction is specific: neutral states should still favor fire, a safe diver above or below should favor movement toward it, and danger in the destination row should block that movement.

## turn 9

The saved activations support the diagnosis: adding a diver flipped its detector from −0.9996 to +0.9988, yet all three relevant logits stayed exactly unchanged. In the neutral row-4 state, fire’s logit was 71.52 versus down’s 65.95 and up’s 58.39, so reconnecting a signal alone would not fix the unequal competition. The first candidate now restores those paths and adjusts the movement margins without changing any input detector. I’ll check its behavior on controlled states before spending episodes on it.

## turn 10

The first causal test succeeded on direction selection: a diver above changed the up probability from effectively zero to 99.8%, and a diver below changed down from 0.4% to 99.9%. A dangerous destination still blocked the move, and ordinary empty states still favored fire. Two probes revealed limitations worth tracking: a current-row diver can suppress an urgent ascent, and its negative contribution to the danger detector can mask another nearby threat. I’ll measure the overall effect before deciding which of those interactions matters most in play.

## turn 11

The paired test shows a real but modest improvement: +1.20 points with a standard error of 0.39. Movement increased in the predicted directions, but the edited network’s shorter episodes suggest that pursuit is introducing risks rather than fully restoring the policy. I’ll save this as the first supported checkpoint and inspect the edited traces for collisions, oxygen failures, and oscillation between diver rows. That should tell us whether to weaken pursuit, repair the danger interaction, or give oxygen control priority.

## turn 12

The edited traces show that diver collection now works, but pursuit can override surfacing and can pull the submarine into a row where a diver masks danger. The one-grid-step reconnection is therefore too strong for these nearly binary diver units. I’ll test a weaker effective signal by keeping reward–danger cancellation intact while moving the diver detectors below saturation: one diver will produce a smaller activation change. This should still guide movement, but it should no longer cancel the low-oxygen ascent signal or suppress escape so strongly.

## turn 13

The weaker candidate changes only the diver detectors’ operating range; the directional wiring and action calibration remain fixed. That makes this a clean strength test rather than a different policy. I’ll check whether it retains useful pursuit while recovering ascent in the presence of a current-row diver. I’ll also probe the combined diver-plus-enemy cases explicitly, since those—not isolated enemies—caused the observed safety failure.

## turn 14

The strength test behaved as predicted: safe diver pursuit remains strong at about 90%, while a current-row diver no longer blocks urgent ascent—the up probability is now 99.8%. Competing downward pursuit also loses to the oxygen signal in the tested state. The remaining concern is danger masking: a diver beside an enemy still leaves a small chance of entering that row, and escape from that combined state is poor. I’ll first measure this weaker version by paired play, then test the danger threshold separately.

## turn 15

The weaker diver signal produced a much larger gain: 12.20 versus 2.16, with a paired improvement of 10.04 ± 1.02 standard error. That strongly supports repairing effective signal strength rather than simply adding the largest possible connection. I’ll preserve this checkpoint and make the next change narrowly: move the eight danger-detector biases one integer step toward greater sensitivity. The prediction is that combined diver-and-enemy states will trigger avoidance, while distant enemies that can safely be shot will still permit firing.

## turn 16

The weaker version’s traces show both genuine oxygen-control improvements and a clear remaining collision example: an enemy at column 6 was ignored when a diver occupied column 7 in the same row. That is exactly the cancellation problem the bias change targets. I’ll repeat the controlled probes with the more sensitive danger thresholds. Success means blocking the masked dangerous destination and escaping the masked current-row threat, without losing safe diver pursuit.

## turn 17

The danger-threshold change passed the causal test. The masked current-row threat now produces a 97.6% combined chance of moving away, versus essentially certain fire in the previous candidate; entry into the masked dangerous destination is also suppressed. Safe pursuit remains about 89%, and urgent ascent remains 99.8%, so the change is selective rather than a general movement boost. I’ll now test whether that safety improvement translates into a reliable episode-score gain.

## turn 18

The more sensitive danger version scored 13.42, with a paired gain of 11.27 ± 1.35 over the original. Its advantage over the 12.20 checkpoint is not yet statistically clear, although the controlled safety improvement is clear. I’ll keep both checkpoints and test one further threshold step rather than assume that more sensitivity is always better. This stronger setting may prevent more collisions, but it could also abandon enemies that the submarine should shoot.

## turn 19

The latest traces reveal another failure that thresholds alone cannot solve: the policy often moves toward a safe adjacent row even when repeating that move would hit an enemy two rows away. Several deaths followed exactly that pattern under sticky actions. I’ll first finish the danger-strength test, including shootable left-side enemies and these two-step hazards. Those probes will separate the threshold trade-off from the missing look-ahead connections we may need next.

## turn 20

The second threshold step makes the trade-off visible: it avoids the combined threats, but now moves away from a shootable enemy at column 3 about 76% of the time. It also starts avoiding an enemy approaching from behind at column 7 earlier, which could be useful. The two-step hazards remain invisible, as expected. I’ll measure this version before restoring the disconnected left-side detector, which should distinguish a firing opportunity from a reason to flee.

## turn 21

The stronger danger threshold scored 11.71, so it did not improve the previous checkpoint’s mean. Its controlled behavior suggests a reason: it treats a left-side shooting opportunity much like an approaching threat from behind. I’ll now reconnect the seven existing left-danger detectors to their matching fire gates, with baseline cancellation so empty rows are unchanged. This should restore firing at enemies in front while leaving the central danger signal strong enough to demand escape from immediate threats.

## turn 22

The new connections are confined to the fire gate for the same row as each left-side detector. I’ll test both positive cases—shootable enemies in front—and negative cases such as bullets, an enemy behind the submarine, and simultaneous threats on both sides. I’ll also check that the firing preference does not override low-oxygen ascent. This will establish whether the restored feature acts as a useful tie-breaker rather than an unconditional command to fire.

## turn 23

The restored left-side signal correctly brings firing at a shootable enemy back to essentially 100%, and it still yields to bullets and low oxygen. However, a three-object probe exposed an overcorrection: a left-side enemy plus a diver can make firing override an immediate threat on the right. I won’t rely on that strength. I’ll reduce the left detector’s effective activation change, as with the diver repair, and check that safe firing survives while the combined-threat failure disappears.

## turn 24

The weaker left-side variant changes only the detector gain, not which rows or actions it influences. I’ll repeat the same probes so its effect can be compared directly with the rejected stronger version. The key criterion is selective firing: keep shooting a lone enemy in front, but escape the combined left-enemy/diver/right-threat state. If that holds, the next paired play test will measure whether restoring this second disconnected feature adds useful score.

## turn 25

The reduced left-side signal passed: it still fires at the lone shootable enemy, but now escapes the combined threat instead of firing. It also preserves urgent ascent and gives a balanced choice between a nearby firing opportunity and a diver above. I’ll now measure this complete sensory repair—diver direction, calibrated gains, and left-side firing preference—against the original on matched episodes. After that, the most clearly evidenced remaining target is sticky-action overshoot.

## turn 26

Restoring the left-side feature at the weaker strength raised the mean to 17.12, with a paired gain of 14.48 ± 1.58 over the original. That is the strongest checkpoint so far, and its median also rose to 13. I’ll now add a small safety veto from the danger detector two rows ahead to each vertical movement gate. This directly addresses the observed sticky-action deaths: a move should be discouraged when one unintended repeat would enter a dangerous row.

## turn 27

The two-step guard is now wired only into movement gates; it does not directly alter firing or the diver detectors. I’ll test safe pursuit against otherwise identical states with a dangerous second row, including urgent ascent. I’ll also probe the surface and row 1, where the competing gate baselines differ from deeper rows. A successful guard should stop risky overshoot without blocking normal descent, collection, or escape from a current threat.

## turn 28

The guard blocks ordinary pursuit into a two-step hazard and preserves urgent ascent when the path is clear. It has two limits: oxygen urgency plus an additional diver signal can still overpower it, and the near-surface probes reveal unsafe movement floors caused by the action-logit offsets. In particular, closing a down gate at the surface still leaves roughly a 52% chance of moving down. I’ll measure the guard’s net effect, then repair those two localized failures rather than globally suppress movement.

## turn 29

The two-step guard produced a substantial gain: 28.83 points, with a paired improvement of 26.66 ± 1.93 over the original. The rise from the previous 17.12 mean is also large relative to the reported errors, supporting sticky-action overshoot as a major failure mode. I’ll preserve this checkpoint and test a two-integer-step guard. It should block the combined oxygen-and-diver drive, but the test will also reveal whether the stronger safety margin slows collection too much.

## turn 30

The guard’s traces confirm that episodes now last much longer, but dense scenes expose remaining failures: multiple divers can still mask a danger detector, and some deaths occur when all movement gates are effectively closed. The stronger guard addresses only the overshoot part, so I’ll keep those issues separate. This probe checks whether strength two preserves usable pursuit and oxygen ascent while stopping the combined urgency-plus-diver case. It also verifies that immediate escape is still available when staying put is dangerous.

## turn 31

Strength two blocks the previously unsafe combination of urgent ascent and a diver beyond the hazard. It leaves clear-path oxygen ascent at 99.9%, but reduces ordinary pursuit to roughly a 24% move probability per step. That may still be enough to intercept divers, and the added waiting time could reduce repeated movement. I’ll use paired episodes to decide whether this safety–collection trade-off is worthwhile.

## turn 32

The stronger guard scored 22.52, below the one-step guard’s 28.83, so I won’t keep it as tested. The probes suggest a specific confound: the “absent danger” activation is not exactly −1, so doubling the guard also shifts safe movement thresholds and slows pursuit. I’ll correct that baseline mismatch using two existing position units as matched inactive references, while preserving their row-detection function. This will test stronger hazard rejection without the unintended safe-state penalty.

## turn 33

The reference correction is structural: it changes the inactive branch of two row detectors and relocates other uses of the old reference, rather than adjusting weights to episode scores. I’ll verify that safe pursuit returns to its pre-guard probability while the dangerous two-step case remains blocked. I’ll also check the surface, bottom row, and combined-threat probes to catch unintended effects from reusing those position units. If those invariants hold, a paired play test can isolate the value of the stronger guard.

## turn 34

The matched-reference test worked as intended: safe pursuit returned to about 73–75%, while the combined oxygen-and-diver two-step hazard remains blocked. Surface exit, bottom-row pursuit, safe firing, and the tested combined-threat escape all retained their expected behavior. The unsafe surface movement floor remains, but it is unchanged and will be addressed separately. I’ll now measure whether stronger, baseline-neutral look-ahead improves survival in practice.

## turn 35

Matching the references recovered pursuit, but the stronger guard’s mean of 25.90 still did not clearly beat the simpler one-step guard at 28.83. I’ll return to that best-supported checkpoint for the next repair. The near-surface probes showed a distinct output-margin failure: even a closed movement gate can beat firing in rows 0 and 1. I’ll add a row-specific safe-waiting offset to fire, leaving deeper-row decisions almost unchanged, and test two strengths.

## turn 36

The saved logits make the surface problem explicit: with danger directly below, down still had logit 21.00 versus fire’s 15.43. In row 1, the safety margin was only about 1.9 logits, leaving a substantial chance of entering danger. The new unit adds a waiting preference only near the surface and compensates its inactive branch elsewhere. I’ll check both blocked and clear paths, plus urgent surfacing, before increasing its strength.

## turn 37

The first strength fixed the large failure: waiting now wins about 99.3% of the time at an unsafe surface, and row-1 entry into danger is effectively suppressed. Clear descent and urgent surfacing still work. Because a residual 0.4% unsafe-down probability can accumulate during repeated waits, I’ll test a second strength. The important safeguard is that it must not strand the submarine at a safe surface.

## turn 38

The second-strength candidate differs by only two output integers from the first-strength version. I’ll repeat the same boundary tests so we can see the safety gain and any cost in leaving the surface. Normal deeper-row pursuit should remain nearly unchanged because the added unit’s inactive contribution is compensated. If clear descent remains probable and unsafe descent disappears, this is the version I’ll take to paired play.

## turn 39

Strength two removes the unsafe descent in the tested boundary states. It reduces clear-surface descent to 45.5% per step, but that is a short wait rather than a deadlock, and oxygen does not drain while the submarine is surfaced. Row-1 descent, urgent surfacing, and deeper-row pursuit remain functional. I’ll now test whether the reduced re-entry risk improves episode scores.

## turn 40

The surface repair raised the mean to 34.51, with a paired gain of 32.23 ± 2.01 and a median of 39. I’ll save it as the new best checkpoint. The next targeted issue is oxygen priority: when ascent is temporarily blocked, the restored diver pathway can send the submarine downward again, creating oscillation and more sticky-action exposure. I’ll add a low-oxygen veto to downward pursuit, while leaving downward escape possible when the current row is dangerous.

## turn 41

The latest supported repair averaged 34.51 points, compared with 2.28 for the original on the same 128 episodes. The traces still show late evasions into crowded rows, and downward diver pursuit may also compete with urgent surfacing. The saved candidate addresses only that second issue: it inhibits downward pursuit when the existing low-oxygen detector is active. I’ll verify the saved edits, then probe whether this inhibition preserves normal pursuit and emergency escape.

## turn 42

The pending candidate differs from the supported checkpoint in just six downward gates and their baseline-cancellation connections. That makes the test fairly specific: healthy-oxygen pursuit should stay unchanged, while low-oxygen pursuit should favor ascent or waiting. I’ll also test an immediate threat with ascent blocked, because suppressing the only escape would be a serious regression. The probes include healthy-oxygen and no-diver controls to check that the oxygen detector is selecting the intended situations.

## turn 43

The oxygen veto behaved as intended during ordinary pursuit, but failed the emergency control: with danger above and beside the submarine, it assigned 56% probability to moving upward into the danger. Healthy-oxygen escape was still reliable, so the new veto caused the regression; I won’t keep it. I’ll return to the supported checkpoint and examine the late evasions instead. The danger weights give enemies at column 7 only a small residual after reward-channel cancellation, which may explain why the policy waits until they reach column 6.

## turn 44

The supported checkpoint is restored. I’ll summarize the recorded states around those late evasions, then change only the column-7 reward weights in the eight danger detectors, from −3 to −2. This raises the net signal for a fish or submarine at that column without changing bullet weights or diver-pursuit connections. Earlier evasion and safer destination selection, with ordinary collection preserved, would support this repair.

## turn 45

The trace summary supports the late-warning hypothesis: across 53 recorded encounters with a current-row enemy at column 7, the mean firing probability was 0.868; at column 6 it was 0.001. All four traced deaths included that late switch from firing to evasion. I’ll probe the one-step repair with current-row and destination-row threats, plus shootable-left-enemy and diver controls. A diver masking a simultaneous threat is a separate failure mode, so I’ve included that case too.

## turn 46

The one-step change produced the predicted response: an isolated enemy at column 7 now prompts evasion, and destination-row threats block entry. The controls still fire at shootable left-side enemies and approach an unopposed diver. A diver at column 3 can still mask the right-side threat, so this is a partial repair. I’ll measure it on paired episodes before deciding whether a stronger change is warranted.

## turn 47

Earlier warning did not improve episode performance: it scored 26.68, below the supported checkpoint’s 34.51, so I’ll revert it. The probes exposed another problem: when immediate danger blocks one direction and the two-step guard blocks the other, both movement gates nearly saturate shut, leaving little preference for the safer escape. I’ll test a current-row danger input that raises both movement gates during an emergency. The existing destination veto should remain stronger, allowing a safe first move without encouraging movement into immediate danger.

## turn 48

The early-warning traces show why local evasion accuracy is not enough: some episodes still ended through sticky-action overshoots or delayed surfacing. The new candidate instead targets the comparison between escape routes. I’ll test mirrored cases with immediate danger on one side and danger two rows away on the other; a useful repair should prefer the safe first step in both directions. Neutral pursuit, left-side firing, and low-oxygen escape controls will check for unintended effects.

## turn 49

The escape input fixed the mirrored emergency tests: it chose the immediately safe direction with probability essentially 1 in both cases. It also preserved blocked-pursuit behavior, but firing at a shootable left enemy fell to 51%, an important cost. I’ll measure the net effect rather than assume the emergency improvement outweighs that cost. If it does not improve play, the next test will narrow the danger threshold so weak peripheral signals do not trigger escape.

## turn 50

The escape-input candidate scored 32.27, so it has not clearly improved on the 34.51 checkpoint, although it remains far better than the original. The probe results suggest that firing opportunities may be lost when weak peripheral danger starts driving movement. I’ll move the danger-detector biases from −2 to −3 while retaining the escape connections. This should reduce responses to weak signals while leaving central threats strong enough to select a safe escape.

## turn 51

Only the eight danger biases changed; the escape connections and other repairs are unchanged. I’ll repeat the same probes so we can distinguish threshold calibration from changes elsewhere in the network. Restored left-side firing together with reliable central-threat escape would support the adjustment. If masked threats are missed again, the stricter threshold will be too costly.

## turn 52

The stricter threshold retained the emergency-route behavior and restored firing at the shootable left enemy to 99.5%. It also continued to reject the tested masked destination threat and ascend with low oxygen. Safe diver pursuit rose to about 91%, which may help collection but could increase sticky-action overshoots. I’ll now test the calibrated candidate on paired episodes to measure that tradeoff.

## turn 53

The calibrated escape candidate scored 30.43, again without improving on the supported checkpoint. Its safe-diver movement probabilities are also much higher than the checkpoint’s roughly 58%, so the escape repair has changed ordinary pursuit as well as emergencies. I’ll test a small downward adjustment to both movement logits in submerged states, while retaining the relative preference between escape routes. This uses a spare unit to provide a finer offset than the coarse output-bias grid allows.

## turn 54

The fine-offset candidate is saved, and I’ll probe it before another episode test. The intended effect is to slow ordinary diver pursuit without weakening the emergency preference for the safer direction. Surface exit and urgent ascent should remain effective. I’ll compare one and two units of offset, since too much suppression could return the policy to ignoring divers.

## turn 55

One unit of offset brought safe pursuit back to about 59–61%, while both emergency-route tests still chose the safer direction with probability essentially 1. Left-side firing stayed at 99.9%, and urgent ascent remained strong at 99.1%. Surface exit is faster than in the supported checkpoint because of the earlier danger-threshold change, so this candidate still needs episode testing. I’ll measure this strength before trying the larger offset.

## turn 56

The one-unit offset scored 34.15, essentially matching the earlier checkpoint rather than improving it. That supports the idea that moderate pursuit is preferable to the faster version, but it does not yet establish a benefit from the added escape circuitry. I’ll test the promised stronger offset and check whether urgent surfacing or threat escape becomes too hesitant. The episode test will determine whether additional caution helps or merely slows collection.

## turn 57

The stronger offset changes only four output integers; the detectors and movement gates are untouched. This makes it a clean test of how much movement suppression these gates tolerate. I’ll include unsafe surface descent, deep urgent ascent, and mirrored escape cases alongside diver pursuit. A reduction in unnecessary movement is useful only if the policy can still leave danger and reach oxygen reliably.

## turn 58

The doubled offset preserved reliable emergency escape and safe surface waiting, but reduced ordinary pursuit to 17–18% per step. Urgent ascent also fell from 99.1% to 94.1%, so there is a real risk of missing divers or surfacing too slowly. I’ll measure it once to settle that tradeoff. Unless the episode results show a clear benefit, I’ll return to the less suppressive checkpoint.

## turn 59

The stronger offset scored 27.16, confirming that it suppresses too much useful movement. I’ll restore the supported checkpoint rather than keep adjusting general movement probabilities. A more specific concern is the softened diver detector: two divers in one row may drive it much harder than one, undoing the balance with oxygen and danger signals. I’ll inspect the low-oxygen trace and then compare one-diver and two-diver inputs directly.

## turn 60

The inspected trace shows a genuine oxygen failure: the submarine waited below a dangerous row, then ran out while ascending. That argues against simply delaying surfacing to slow the difficulty ramp. I’ll now isolate diver-count effects under both healthy and low oxygen, including threats partly masked by reward inputs. This should separate excessive pursuit strength from weaknesses in the danger and oxygen signals.

## turn 61

The probes confirmed a specific failure: with low oxygen, one current-row diver gives 99.9% upward movement, but two make the submarine keep firing. Two divers below also compete almost evenly with urgent ascent, and two peripheral divers can mask a central threat. I’ll first strengthen oxygen priority in the six ordinary upward gates, while strengthening their immediate and two-step danger vetoes so urgency cannot simply force unsafe ascent. A small upward-logit correction will compensate for the changed empty-row baseline.

## turn 62

The candidate changes only the ordinary upward gates; the special near-surface gates and all downward gates remain unchanged. I’ll repeat the multiplicity probes to check whether two current-row divers now permit urgent ascent. The key safety control is an enemy in the immediate destination row, which should still block upward movement. I’ll also test whether the stronger oxygen signal wins over two divers below without making healthy-oxygen pursuit too eager.

## turn 63

The new upward gates fixed the targeted oxygen failure: two current-row divers now produce essentially certain ascent, including from row 8. Immediate destination danger still blocks ascent, and an emergency with danger above still selects downward escape. Upward probability with two divers below improved from 53.5% to 90.1%, though the separate masked-danger problem remains. I’ll now measure whether this priority repair improves episode scores.

## turn 64

The oxygen-priority repair scored 31.93, so it has not earned a place over the supported checkpoint despite fixing its probe case. I’ll revert it and address the masked-danger failure directly. I’ll reduce selected negative reward weights and reduce the matching positive danger weights by the same integer amount. That preserves the signal for fish and submarines, which occupy both channels, while reducing how much a separate diver can cancel their danger signal.

## turn 65

The stored activations pinpoint the masking: adding two peripheral divers changed the row-5 danger unit from about +1.000 to −0.516, and the downward gate opened. The paired edit leaves the net fish/submarine weights unchanged, so it should avoid the earlier-warning side effect that hurt performance. I’ll test masked threats in the current row, destination row, and two-step lookahead row. Bullet-only controls will check the cost of reducing the positive danger weights.

## turn 66

The first paired edit blocks the masked immediate threat and restores escape from the masked current-row threat. It still permits movement toward the two-step hazard when three divers are pulling the same way, so it does not solve every priority conflict. I’ll test a second paired reduction, again preserving fish/submarine signals exactly. This further reduces diver masking but removes the earliest bullet warning at columns 2 and 8, so the closer-bullet controls are especially important.

## turn 67

The second strength leaves only small negative reward weights at columns 3 and 7; divers elsewhere no longer subtract from the danger detector. Fish and submarine signals are still unchanged by construction. I’ll verify that closer bullets remain actionable and that ordinary collection survives. If those controls hold, an episode test will show whether less masking outweighs the loss of peripheral bullet warning.

## turn 68

The stronger paired edit preserved escape from nearby bullets and blocked the tested masked immediate threats, including the low-oxygen case. It also reduced the unsafe two-step approach from 99.7% to 81.0%, though that remains too high. The isolated-enemy controls retained their previous behavior. I’ll measure this candidate on paired episodes before making any further changes.

## turn 69

The stronger unmasking edit scored 35.16, with a paired gain of 33.01 ± 1.91 over the original. That is well supported against the original, but its small lead over the 34.51 checkpoint is not statistically decisive. I’ll also measure the weaker paired edit, which retains more peripheral bullet warning. Comparing both strengths will help choose the safer basis for the final repair.

## turn 70

The stronger unmasking candidate is preserved in a checkpoint. Its traces still include collision deaths and an oxygen-related death, so the remaining weaknesses are not confined to a single detector. The weaker version is now loaded, with all other tensors identical. I’ll run the same paired protocol to measure its bullet-warning versus masking tradeoff.

## turn 71

The weaker unmasking edit scored 32.53; neither strength clearly beats the other given the uncertainty, but the stronger one corrected more of the masking in the probes. I’ll now test it with the calibrated escape repair, which previously improved route selection but did not improve the overall score. The combination may help if unmasking gives that escape mechanism more reliable inputs. I’ll retain it only if the controls hold and the episode results support it.

## turn 72

The traces show two concrete residual failures: a nearly random escape choice between differently hazardous routes, and a sticky-action chain from row 3 toward the surface despite later requests to stop or move down. The combined candidate addresses the first issue, so I’ll test that before changing surface behavior. I’ve included row-3 diver-pursuit probes to establish a baseline for the second issue. That will let the next test extend the existing near-surface inhibition rather than introduce a separate control rule.

## turn 73

The combination passes the main controls: it blocks the masked destination threat, retains reliable left-side firing, and chooses the safer route in both mirrored escape tests. Ordinary pursuit remains moderate, around 59–61%. The two-current-diver oxygen failure remains, and the row-3 probes still show strong attraction toward row-2 divers. I’ll measure the combination now, then decide whether to extend the near-surface inhibition on this candidate or on the simpler unmasking checkpoint.

## turn 74

The combination scored 42.27, with a paired gain of 40.22 ± 1.90 over the original. It also exceeds the separate unmasking and escape candidates by more than their approximate combined uncertainty, supporting the idea that these repairs complement each other. I’ll preserve it as the new best checkpoint. Next I’ll test a two-connection extension of the existing near-surface inhibitor to row 3, aimed at the observed sticky-action surface death while preserving urgent ascent.

## turn 75

The edit adds the row-3 position signal to the existing near-surface inhibitor, with a matching reference connection to cancel its effect elsewhere underwater. I’ll check that it suppresses ordinary ascent toward row-2 divers but still permits low-oxygen ascent and escape when upward is the only safe direction. Downward pursuit and deeper-row behavior should remain unchanged. Those controls will determine whether this is a useful safety margin rather than a blanket movement restriction.

## turn 76

The one-step surface margin behaved as intended. Ordinary row-3 pursuit toward row 2 is now almost absent, while urgent ascent remains around 99% and the tested emergency escape still goes upward when necessary. Downward pursuit and the deeper-row control are unchanged. I’ll measure whether avoiding those surface-bound movement chains compensates for the missed row-2 collection opportunities.

## turn 77

The surface margin scored 37.90, below the 42.27 checkpoint, so I won’t keep it or strengthen an inhibition that already nearly eliminates the targeted pursuit. I’ll restore the best checkpoint for one final mechanistic test: the confirmed failure to ascend when two divers occupy the current row. The candidate will strengthen oxygen and emergency-escape inputs together, with still stronger immediate-danger vetoes and a matched two-step guard. A small oxygen-specific upward offset will also address the near-tie between ascent and downward pursuit when both gates saturate.

## turn 78

The final candidate is saved. I’ll repeat the failing two-diver oxygen cases and the mirrored emergency-route tests, then check combinations of current danger, destination danger, and multiple divers. These are the cases most likely to expose an unsafe interaction between the stronger inputs. If the safety controls fail, I’ll reject the candidate without an episode test; otherwise, it gets one paired evaluation before the remaining passes are used for validation.

## turn 79

The final candidate passed the stress tests. Two current-row divers now permit 99.9% urgent ascent, the mirrored emergency-route tests still choose the safer direction, and immediate destination threats remain vetoed even when divers are present. Left-side firing stays at 99.8%; the main ordinary-play change is upward pursuit dropping from about 59% to 45%. I’ll now test whether fixing the oxygen failure outweighs that reduction in pursuit speed.

## turn 80

The final priority candidate scored 39.83, which does not establish an improvement over the simpler 42.27 checkpoint. I’ll submit the simpler checkpoint and stop making edits. The remaining four passes will be validation only: 768 practice episodes in total, with 256 paired against the original. I’ll also save an explicit parameter audit so the submitted weights can be checked against the chosen checkpoint.

## turn 81

The last candidate scored 39.83 ± 1.97, providing no clear improvement over the retained repair’s 42.27 ± 1.88, so the saved network remains `best_7`. Its 419 targeted integer changes are now frozen; I will use the remaining passes for validation rather than further tuning. First, I will compare it with the original quantized network on 128 fresh, matched episodes. A large paired gain would support the repair, while a substantial drop would indicate that its earlier result overstated its reliability.

The last candidate scored 39.83 ± 1.97, providing no clear improvement over the retained repair’s 42.27 ± 1.88, so the saved network remains `best_7`. Its 419 targeted integer changes are now frozen; I will use the remaining passes for validation rather than further tuning. First, I will compare it with the original quantized network on 128 fresh, matched episodes. A large paired gain would support the repair, while a substantial drop would indicate that its earlier result overstated its reliability.

## turn 83

The last candidate scored 39.83 ± 1.97, providing no clear improvement over the retained repair’s 42.27 ± 1.88, so the saved network remains `best_7`. Its 419 targeted integer changes are now frozen; I will use the remaining passes for validation rather than further tuning. First, I will compare it with the original quantized network on 128 fresh, matched episodes. A large paired gain would support the repair, while a substantial drop would indicate that its earlier result overstated its reliability.

## turn 84

The first validation batch scored 39.13 versus 2.75 for the original, a paired gain of 36.38 ± 1.85 standard error. The repair did better in 125 of 128 episodes, confirming a substantial improvement beyond the selection batch. I will leave every integer unchanged and run 256 additional edited-network episodes to estimate its mean more precisely. A similar result would support reliable recovery; a much lower mean would weaken that conclusion.

## turn 85

The next 256 episodes averaged 40.22 ± 1.37 standard error, consistent with the first validation batch’s 39.13. This supports a mean near 40 rather than relying on the higher selection result. Before the final two batches, I will verify that the saved integers still match the frozen checkpoint and record both results in the notes. This audit only reads weights and existing results; it does not evaluate the network or change any parameters.

## turn 86

The audit confirmed that all six tensors exactly match the frozen checkpoint, with 419 changed integers and unchanged output biases. Both validation batches so far support performance near 40 points per episode. I will now run another 256 fresh episodes without changing the network. A comparable mean would strengthen that estimate, while a substantial decline would suggest more variability than the first batches revealed.

## turn 87

The third validation batch averaged 37.09 ± 1.42 standard error, lower than the preceding batches; the pooled mean so far is approximately 38.8 across 640 episodes. I will report the full validation aggregate rather than the more favorable selection result. The final pass will compare the unchanged repair and original on another 128 matched episodes, bringing validation to 768 edited episodes and 256 paired comparisons. Another large paired gain would confirm that the improvement persists across fresh game randomness.

## turn 88

The final paired batch showed a gain of 35.12 ± 2.08 standard error, consistent with the earlier validation gain of 36.38. The frozen repair therefore retains a substantial advantage, although its validation scores are lower than its selection score. I will now calculate the pooled results directly from the episode files, excluding all development episodes, and perform one final checkpoint audit. No weights will change; this step records the submission and its measured uncertainty.

## turn 89

**The final repair is saved and active.** It changes **419 of 20,486 integers (2.05%)**, with all scales and output biases unchanged. No training or whole-tensor rescaling was used.

### What I repaired
- **Disconnected diver features:** First-layer diver detectors had no surviving downstream connections. I reconnected them to directional gates and softened their activation so pursuit would not overwhelm oxygen-related ascent.
- **Shooting and movement balance:** Restored the left-side enemy-to-fire pathway and calibrated selected gates and small, context-dependent action offsets.
- **Danger masked by divers:** Adjusted paired danger/reward connections to reduce cancellation from nearby divers while preserving isolated fish/submarine signals.
- **Unsafe movement:** Added two-step hazard guards for sticky-action repeats, safer waiting near the surface, and current-danger signals that help distinguish escape directions.

Controlled probes established the intended effects. For example, safe diver-above/below states originally produced **99.6% fire**; the final repair instead chose **up 58.7%** or **down 60.6%**, respectively. Separate probes confirmed dangerous-destination vetoes and preserved shooting at suitable targets. I tested several strengths and rejected alternatives that harmed safety or episode performance.

### Fresh validation after freezing the weights
| Measurement | Result |
|---|---:|
| Edited mean, **768 episodes** | **38.58**, SE **0.81** |
| 95% confidence interval | **37.00–40.16** |
| Median score | **43** |
| Original / edited means, **256 matched episodes** | **2.67 / 38.42** |
| Paired improvement | **+35.75**, SE **1.39** |
| Edited better / worse / tied | **240 / 13 / 3** |

All development episodes were excluded from these validation statistics. The final audit confirmed that the active integers match `submission.npz` and the frozen `best_7` checkpoint.

This is substantial recovery, though still below the supplied full-precision score of 51.3. These measurements are practice-validation results; the unseen scoring result remains unknown.
