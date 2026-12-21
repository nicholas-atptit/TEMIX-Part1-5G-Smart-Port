"""Task 2 decision matrix, engineering handoff and compact diagnostic figures."""
from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.task1_data import DEVICE_TYPES, TECH


TYPE_NAME = {"agv":"AGV", "quay_crane":"Quay crane", "yard_crane":"Yard crane"}
TECH_NAME = {"LTE":"LTE","NR_NSA":"5G NSA","NR_SA":"5G SA","WIFI6":"Wi-Fi 6"}
COLORS = ("#3C70A4", "#92645A", "#157C74", "#B46F24")
KEY = ["device_type","tech"]


def decision_matrix(req, tables, comparison, robust):
    denominator=tables["denominator_sensitivity"]
    strict=denominator.loc[denominator.policy.eq("A_OBSERVED_STRICT")].set_index(KEY)
    recorded=denominator.loc[denominator.policy.eq("A_OBSERVED_AS_RECORDED")].set_index(KEY)
    failure=denominator.loc[denominator.policy.eq("B_CONFIRMED_BOUNDARY_MARKER")].set_index(KEY)
    conservative=denominator.loc[denominator.policy.eq("C_NOMINAL_ABORT_UNAVAILABLE")].set_index(KEY)
    latency=tables["latency_percentiles"].set_index(KEY)
    assurance=tables["tail_assurance"].set_index(KEY)
    reliability=tables["session_reliability"].set_index(KEY)
    kpi=tables["kpi_summary"].loc[lambda x:x.metric.eq("UL_STRICT")].set_index(KEY)
    rows=[]
    for device,tech in strict.index:
        key=(device,tech)
        a,a_raw,b,c=(frame.loc[key] for frame in (strict,recorded,failure,conservative))
        t, ci, loss, ul_t=(frame.loc[key] for frame in (latency,assurance,reliability,kpi))
        target=req.loc[device]
        ul,rtt=a.ul_empirical,a.rtt_empirical
        state="INSUFFICIENT_EVIDENCE" if "INSUFFICIENT_EVIDENCE" in (ul,rtt) else "PASS" if ul==rtt=="PASS" else "FAIL"
        flagged=int(ul_t.audit_screen_flag_rows)
        if state=="INSUFFICIENT_EVIDENCE":
            decision=state
        elif flagged:
            decision="CONDITIONAL"
        else:
            decision="MEETS_EMPIRICAL_REQUIREMENT" if state=="PASS" else "DOES_NOT_MEET_EMPIRICAL_REQUIREMENT"
        fine=comparison[(comparison.device_type==device)&(comparison.level=="C")
                        &((comparison.tech_a==tech)|(comparison.tech_b==tech))]
        supportive=fine.loc[fine.metric_comparison_status.eq("CONDITIONALLY_COMPARABLE")]
        variants=robust.loc[robust.device_type.eq(device)&robust.tech.eq(tech)]
        ul_flips=int(variants.ul_empirical.ne(ul).sum())
        rtt_flips=int(variants.rtt_empirical.ne(rtt).sum())
        all_policies=denominator.loc[denominator.device_type.eq(device)&denominator.tech.eq(tech)]
        policy_flips=int((all_policies.ul_empirical.ne(ul)|all_policies.rtt_empirical.ne(rtt)).sum())
        if state=="PASS":
            disposition="PILOT_CANDIDATE_WITH_UNRESOLVED_UL" if flagged else "PILOT_CANDIDATE_WITHOUT_ASSURANCE"
        elif "PASS" in (ul,rtt):
            disposition="ONE_THRESHOLD_MET_ONLY; CONTROL_REDESIGN_OR_RETEST"
        else:
            disposition="DOES_NOT_SUPPORT_PRIMARY_USE_IN_TESTED_CONFIGURATION"
        rows.append(dict(device_type=device,tech=tech,observed_seconds=int(loss.observed_seconds),sessions=int(loss.sessions),
            unique_devices=int(loss.unique_devices),nominal_scheduled_seconds=int(loss.nominal_scheduled_seconds),
            ul_floor_mbps=target.ul_min_mbps,ul_target_pct=target.ul_availability_pct,ul_observed_pct=a.ul_availability_pct,
            ul_observed_eligible_seconds=int(a.ul_denominator_seconds),ul_threshold_successes=int(a.ul_success_seconds),ul_empirical=ul,
            ul_as_recorded_pct=a_raw.ul_availability_pct,ul_as_recorded_empirical=a_raw.ul_empirical,
            ul_iid_free_cohort_lower_pct=ul_t.ul_day_block_lower_pct,ul_iid_free_cohort_upper_pct=ul_t.ul_day_block_upper_pct,
            ul_conditional_interval_status=ul_t.ul_interval_status,
            ul_b_boundary_pct=b.ul_availability_pct,ul_c_nominal_abort_pct=c.ul_availability_pct,
            ul_scheduled_best_pct=a.scheduled_ul_upper_pct,ul_scheduled_worst_pct=a.scheduled_ul_lower_pct,
            rtt_percentile=target.rtt_percentile,rtt_threshold_ms=target.rtt_max_ms,rtt_observed_ms=t.rtt_empirical_ms,
            rtt_exceedances=int(t.rtt_exceedances),rtt_observed_eligible_seconds=int(t.eligible_rtt_seconds),
            rtt_exceedance_pct=t.rtt_exceedance_pct,rtt_empirical=rtt,rtt_b_boundary_ms=b.rtt_required_quantile_ms,
            rtt_c_nominal_abort_ms=c.rtt_required_quantile_ms,
            recorded_abort_sessions=int(loss.aborted_sessions),recorded_abort_session_pct=loss.link_loss_session_pct,
            nominal_post_abort_unknown_seconds=int(loss.nominal_unobserved_post_abort_seconds),observed_joint_empirical=state,
            feasibility_classification=decision,statistical_assurance=ci.statistical_assurance,
            unresolved_ul_magnitude_rows=flagged, data_limitations="UL units unverified in flagged readings" if flagged else "Synthetic observed cohort",
            fine_support_ul_contrasts=int(supportive.metric.eq("UL_AVAILABILITY").sum()),
            fine_support_rtt_contrasts=int(supportive.metric.eq("RTT_THRESHOLD_EXCEEDANCE").sum()),
            sensitivity_policy_any_threshold_flips=policy_flips,robustness_ul_flips=ul_flips,robustness_rtt_flips=rtt_flips,
            operational_disposition=disposition))
    return pd.DataFrame(rows)


def recommendations(matrix):
    cell=matrix.set_index(KEY)
    q=cell.loc[("quay_crane","WIFI6")]
    y=cell.loc[("yard_crane","NR_SA")]
    a=cell.loc[("agv","NR_SA")]
    w=cell.loc[("agv","WIFI6")]
    records=[
        dict(device_type="quay_crane",operational_recommendation="Pilot private Wi-Fi 6 on the measured crane corridor, with a locally enforced safe pause on link degradation.",
             candidate_or_mix="Wi-Fi 6 pilot. Evaluate a separate secondary path only after route-level failover tests.",
             supporting_metrics=f"Wi-Fi 6 observed UL {q.ul_observed_pct:.3f}%, P99.9 {q.rtt_observed_ms:.1f} ms, {q.recorded_abort_sessions}/{q.sessions} aborts.",
             required_changes_and_assumptions="Instrument AP identity and roaming, verify interference and concurrent camera load, map redundant coverage, and test fail-safe state and handoff at berth extremes.",
             limiting_evidence="Empirical pass only. Fine Wi-Fi versus 5G SA comparison lacks sufficient exposure. Availability under real load, AP identity and failover remain unverified."),
        dict(device_type="yard_crane",operational_recommendation="Use 5G SA as a conditional pilot candidate after verifying disputed uplink values and all scheduled exposure.",
             candidate_or_mix="5G SA pilot. Keep Wi-Fi 6 as a separate test candidate for video coverage; measure its control tail before assigning that role.",
             supporting_metrics=f"5G SA strict UL {y.ul_observed_pct:.3f}%, P99.9 {y.rtt_observed_ms:.1f} ms. Scheduled UL bounds {y.ul_scheduled_worst_pct:.3f}–{y.ul_scheduled_best_pct:.3f}%.",
             required_changes_and_assumptions="Recollect UL with calibrated units across stack geometries, confirm operator QoS and coverage commitments, and measure whether additional cells or edge compute address the observed bottleneck.",
             limiting_evidence="Only 5G SA meets both observed thresholds in this cell group. All yard fine contrasts lack adequate support. No operator feature is assumed."),
        dict(device_type="agv",operational_recommendation="Keep time-critical control local and use wireless for supervised traffic until a new route trial verifies P99.99 and fail-safe operation.",
             candidate_or_mix="Trial 5G SA for telemetry and compare an instrumented private Wi-Fi 6 path. Consider redundant links only after measuring joint outages and switchover.",
             supporting_metrics=f"5G SA UL {a.ul_observed_pct:.3f}%, P99.99 {a.rtt_observed_ms:.1f} ms. Wi-Fi 6 UL {w.ul_observed_pct:.3f}%, P99.99 {w.rtt_observed_ms:.1f} ms.",
             required_changes_and_assumptions="Collect independent route traversals under motion and load, instrument failover and latency budgets, and validate local stop/recovery with the equipment owner.",
             limiting_evidence="Every tested technology misses the observed RTT bound. Tight tail evidence and dual-path dependence remain unresolved."),
    ]
    for row in records:
        row["decision_matrix_evidence"]="outputs/task2/feasibility_matrix.csv"
        row["operational_evidence"]="outputs/task2/operational_diagnostics.csv; outputs/task2/spatial_diagnostics.csv"
    return pd.DataFrame(records)


def plot_task2(directory, data, req, matrix, comparisons, spatial):
    plt.rcParams.update({"figure.dpi":160, "font.size":9, "axes.spines.top":False,
                         "axes.spines.right":False, "axes.titleweight":"bold"})
    def save(fig,name):
        fig.savefig(directory/name,bbox_inches="tight",metadata={"Software":"TEMIX Task 2"})
        plt.close(fig)

    fig,ax=plt.subplots(figsize=(9,4.3))
    ok=matrix.observed_joint_empirical.eq("PASS").to_numpy().reshape(3,4)
    from matplotlib.colors import ListedColormap
    ax.imshow(ok,aspect="auto",cmap=ListedColormap(["#F7DDDA","#C9E9DA"]),vmin=0,vmax=1)
    ax.set(xticks=range(4),xticklabels=[TECH_NAME[t] for t in TECH],yticks=range(3),
           yticklabels=[TYPE_NAME[t] for t in DEVICE_TYPES],
           title="Observed threshold results by device and technology")
    for i,r in enumerate(matrix.itertuples()):
        condition="\nUL units unresolved" if r.unresolved_ul_magnitude_rows else ""
        ax.text(i%4,i//4,f"UL {r.ul_observed_pct:.2f}%\nRTT {r.rtt_observed_ms:.1f} ms{condition}",
                va="center",ha="center",fontsize=9)
    ax.set_xlabel("Green cells meet both observed thresholds. Statistical assurance remains insufficient.")
    save(fig,"feasibility_matrix.png")

    fig,axes=plt.subplots(1,3,figsize=(11.2,3.6),sharey=True)
    for device,ax in zip(DEVICE_TYPES,axes):
        for tech,color in zip(TECH,COLORS):
            group=data.loc[data.device_type.eq(device)&data.tech.eq(tech)&data.ul_raw_valid]
            values=np.sort(group.ul_mbps.to_numpy(dtype=float))
            ax.step(np.log10(values+1),np.arange(1,len(values)+1)/len(values)*100,where="post",color=color,label=TECH_NAME[tech])
        ax.axvline(np.log10(req.loc[device,"ul_min_mbps"]+1),color="#323B44",ls="--",lw=1)
        ticks=np.array([0,2,20,100,1000,100000])
        ax.set(xticks=np.log10(ticks+1),xticklabels=["0","2","20","100","1k","100k"],title=TYPE_NAME[device],xlabel="As-recorded UL (Mbps, log scale)")
    axes[0].set_ylabel("Percent at or below value")
    axes[-1].legend(loc="lower right",frameon=False,fontsize=8)
    fig.suptitle("Uplink distributions with device thresholds",y=1.02)
    save(fig,"uplink_distributions.png")

    fig,axes=plt.subplots(1,3,figsize=(10.4,3.4),sharey=True)
    for device,ax in zip(DEVICE_TYPES,axes):
        for tech,color in zip(TECH,COLORS):
            values,n=np.unique(data.loc[data.device_type.eq(device)&data.tech.eq(tech)&data.latency_eligible,"rtt_ms"],return_counts=True)
            above=100*(n.sum()-n.cumsum())/n.sum()
            ax.step(values[above>0],above[above>0],where="post",label=TECH_NAME[tech],color=color)
        ax.axvline(req.loc[device,"rtt_max_ms"],color="#474F56",ls="--",lw=1)
        ax.axhline(100-req.loc[device,"rtt_percentile"],color="#A94442",ls=":",lw=1)
        ax.set(yscale="log",xscale="log",title=TYPE_NAME[device],xlabel="RTT (ms)")
    axes[0].set_ylabel("Percent strictly above RTT")
    axes[-1].legend(loc="upper right",frameon=False,fontsize=8)
    fig.suptitle("Observed RTT upper tails and service limits",y=1.02)
    save(fig,"rtt_tail_ccdf.png")

    fig, axes=plt.subplots(1,3,figsize=(11.6,3.4))
    for device,ax in zip(DEVICE_TYPES,axes):
        group=matrix.loc[matrix.device_type.eq(device)].reset_index(drop=True)
        x=np.arange(4)
        ax.scatter(x,group.ul_observed_pct,c=COLORS,label="Observed",zorder=3)
        ax.scatter(x,group.ul_c_nominal_abort_pct,color="#9E3D25",marker="v",label="Nominal abort scenario",zorder=3)
        for i,row in enumerate(group.itertuples()):
            lo,hi=row.ul_iid_free_cohort_lower_pct,row.ul_iid_free_cohort_upper_pct
            if np.isfinite(lo) and np.isfinite(hi):
                ax.vlines(i,lo,hi,color=COLORS[i],linewidth=1.5)
        ax.axhline(req.loc[device,"ul_availability_pct"],ls="--",color="#4F595F",lw=1)
        ax.set(xticks=x,xticklabels=[TECH_NAME[t] for t in TECH],title=TYPE_NAME[device],ylim=(0,103))
        ax.tick_params(axis="x",rotation=20)
    axes[0].set_ylabel("UL threshold availability (%)")
    axes[1].legend(loc="lower right",frameon=False,fontsize=8)
    fig.suptitle("Observed uplink, cohort block intervals and conservative lost time",y=1.01)
    save(fig,"availability_and_abort_sensitivity.png")

    good=comparisons[(comparisons.level=="C")&(comparisons.metric_comparison_status=="CONDITIONALLY_COMPARABLE")].copy()
    if len(good):
        good["display"]=good.device_type.map(TYPE_NAME)+" · "+good.tech_a.map(TECH_NAME)+" − "+good.tech_b.map(TECH_NAME)
        fig,axes=plt.subplots(1,2,figsize=(12.0,4.3))
        for metric,ax,title in zip(("UL_AVAILABILITY","RTT_THRESHOLD_EXCEEDANCE"),axes,("UL availability","RTT threshold exceedance")):
            plot=good.loc[good.metric.eq(metric)].reset_index(drop=True)
            ax.axvline(0,color="#6E7983",lw=1)
            ax.scatter(plot.effect_a_minus_b_pp,np.arange(len(plot)),color="#157C74",zorder=3)
            for i,row in enumerate(plot.itertuples()):
                if np.isfinite(row.conditional_lower_pp) and np.isfinite(row.conditional_upper_pp):
                    ax.hlines(i,row.conditional_lower_pp,row.conditional_upper_pp,color="#157C74")
            ax.set(yticks=np.arange(len(plot)),yticklabels=plot.display,title=title,xlabel="Standardized arm A − B (percentage points)")
        fig.tight_layout(w_pad=2)
        save(fig,"fine_common_support_effects.png")

    quay=spatial.loc[(spatial.device_type=="quay_crane")&(spatial.dimension=="berth_schedule_proxy")
                       &spatial.stratum.isin(["present","absent"])]
    fig,axes=plt.subplots(1,2,figsize=(8.6,3.6))
    for ax,metric,title in zip(axes,("ul_below_threshold_pct","rtt_threshold_exceedance_pct"),
                               ("UL below 30 Mbps","RTT above 50 ms")):
        pivot=quay.pivot(index="tech",columns="stratum",values=metric).reindex(TECH)
        x=np.arange(len(pivot))
        ax.bar(x-.18,pivot["absent"],.36,color="#4B789B",label="Outside berth proxy")
        ax.bar(x+.18,pivot["present"],.36,color="#C57939",label="Inside berth proxy")
        ax.set(xticks=x,xticklabels=[TECH_NAME[t] for t in TECH],title=title,ylabel="% of eligible probe seconds")
    axes[1].legend(frameon=False,fontsize=8)
    fig.suptitle("Quay crane diagnostics by schedule-based ship exposure",y=1.01)
    save(fig,"quay_berth_context.png")


def report(path, matrix, rec, tables, comp, robust, diagnostics, spatial, overlap):
    tail=tables["tail_assurance"]
    select=lambda d,t:matrix.loc[matrix.device_type.eq(d)&matrix.tech.eq(t)].iloc[0]
    q,y,a=select("quay_crane","WIFI6"),select("yard_crane","NR_SA"),select("agv","NR_SA")
    landing=spatial[(spatial.device_type=="quay_crane")&(spatial.tech=="NR_SA")&(spatial.dimension=="berth_schedule_proxy")].set_index("stratum")
    shift=diagnostics[(diagnostics.device_type=="quay_crane")&(diagnostics.tech=="NR_SA")&(diagnostics.dimension=="six_hour_shift")].copy()
    sw=shift.set_index(shift.stratum.astype(int))
    shortlist=comp[(comp.level=="C") & (comp.metric_comparison_status=="CONDITIONALLY_COMPARABLE")]
    contrasts=comp[(comp.device_type=="quay_crane")&(comp.tech_a=="LTE")&(comp.tech_b=="NR_SA")
                   &(comp.metric=="UL_AVAILABILITY")].set_index("level")
    yard_wifi_equal=robust.loc[(robust.device_type=="yard_crane")&(robust.tech=="WIFI6")
                               &(robust.sensitivity=="EQUAL_SESSION_WEIGHTED_RATES")].iloc[0]
    yard_distance=spatial.loc[(spatial.device_type=="yard_crane")&(spatial.tech=="NR_SA")
                              &(spatial.dimension=="local_planar_distance_to_cell_m")&spatial.stratum.notna()].set_index("stratum")
    agv_shift=diagnostics.loc[(diagnostics.device_type=="agv")&(diagnostics.tech=="NR_SA")
                              &(diagnostics.dimension=="six_hour_shift")].copy()
    agv_hours=agv_shift.set_index(agv_shift.stratum.astype(int))
    paths={
        "matrix":"../outputs/task2/feasibility_matrix.csv",
        "sensitivity":"../outputs/task2/denominator_sensitivity.csv",
        "tail":"../outputs/task2/tail_assurance.csv",
        "reliability":"../outputs/task2/session_reliability.csv",
    }
    lines=[
        "# Task 2 connectivity feasibility",
        "",
        f"**{int(matrix.observed_joint_empirical.eq('PASS').sum())} of 12 cells meet both observed thresholds.** Quay-crane Wi-Fi 6 recorded {q.ul_observed_pct:.3f}% UL availability and {q.rtt_observed_ms:.1f} ms P99.9. Yard-crane 5G SA recorded {y.ul_observed_pct:.3f}% strict UL availability and {y.rtt_observed_ms:.1f} ms P99.9. Its scheduled UL bounds are {y.ul_scheduled_worst_pct:.3f}–{y.ul_scheduled_best_pct:.3f}%, so that finding remains conditional. All AGV arms miss P99.99 ≤30 ms. Statistical assurance remains insufficient in every cell. [Decision matrix]({paths['matrix']})",
        "", "## Observed threshold results", "",
        "| Device | Technology | UL availability and outcome | Required RTT percentile and outcome | Aborted / sessions | Decision |",
        "|---|---|---:|---:|---:|---|",
    ]
    lines.extend(f"| {TYPE_NAME[r.device_type]} | {TECH_NAME[r.tech]} | {r.ul_observed_pct:.3f}% {r.ul_empirical} | "
                 f"{r.rtt_observed_ms:.1f} ms {r.rtt_empirical} | {r.recorded_abort_sessions}/{r.sessions} | {r.feasibility_classification} |"
                 for r in matrix.itertuples())
    lines.extend([
        "", f"[Decision matrix]({paths['matrix']}) · [RTT detail](../outputs/task2/latency_percentiles.csv) · [KPI profiles](../outputs/task2/kpi_summary.csv)",
        "", "## Units, loss and dependence", "",
        f"- The official UL label is Mbps. The unit issue remains open in {int(matrix.unresolved_ul_magnitude_rows.gt(0).sum())} yard-crane cells. The strict analysis excludes {int(matrix.unresolved_ul_magnitude_rows.sum()):,} distinct disputed session-seconds from the primary UL denominator while retaining their other eligible metrics. Strict versus as-recorded observed UL leaves {int((matrix.ul_empirical!=matrix.ul_as_recorded_empirical).sum())} changed UL PASS/FAIL decisions. Source records and values are preserved. [Denominator scenarios]({paths['sensitivity']})",
        f"- {overlap['overlap_rows']:,} overlap rows represent {overlap['device_time_groups']:,} coincident device-time groups and {overlap['overlap_sessions']} distinct sessions. All {overlap['same_tech_groups_with_different_payload']:,} same-technology coincident groups have different KPI or positional payloads. Distinct session IDs and different payloads rule out ordinary exact copies. The source does not resolve whether the coincident tests were intended to occur concurrently. [Overlap sensitivity](../outputs/task2/robustness_results.csv) · [Task 1 temporal evidence](../outputs/task1/temporal_integrity.csv)",
        f"- All {int(matrix.recorded_abort_sessions.sum())} aborts occur in quay-crane sessions. Their {int(matrix.nominal_post_abort_unknown_seconds.sum()):,} nominal post-abort seconds remain unobserved. For quay-crane 5G SA, UL availability changes from {select('quay_crane','NR_SA').ul_observed_pct:.3f}% observed to {select('quay_crane','NR_SA').ul_c_nominal_abort_pct:.3f}% in scenario C. All three affected cellular arms have an infinite modelled P99.9 in C because failure opportunities outnumber the admissible tail. The discrete B marker is an analytical sensitivity. [Session reliability]({paths['reliability']}) · [Denominator scenarios]({paths['sensitivity']})",
        f"- Nominal expected upper-tail counts at AGV P99.99 range from {tail.loc[tail.device_type.eq('agv'),'expected_tail_rows'].min():.2f} to {tail.loc[tail.device_type.eq('agv'),'expected_tail_rows'].max():.2f}. As iid-only zero-failure references, P99.9 and P99.99 would require {int(tail.iid_zero_failure_reference_n.min()):,} and {int(tail.iid_zero_failure_reference_n.max()):,} genuinely independent opportunities, respectively. Current session and date counts provide exposure descriptions. Extend a stratified pilot over more independent device-route-day exposures, log link failures and exact timing, and verify latency under production-like load before assurance. [Tail evidence]({paths['tail']})",
        "", "## Fair comparisons and robustness", "",
        f"Fine common support retains {len(shortlist[['device_type','tech_a','tech_b']].drop_duplicates())} device-type/pair contrasts, with {len(shortlist)} effect estimates across UL and RTT. For quay-crane LTE minus 5G SA, the standardized UL difference is {contrasts.loc['B','effect_a_minus_b_pp']:.2f} pp on coarse support and {contrasts.loc['C','effect_a_minus_b_pp']:.2f} pp on fine support. These contrasts describe different populations. Yard-crane LTE versus Wi-Fi 6 has zero fine shared strata. The Task 1 comparison rule is unchanged. Intervals were withheld for {int(shortlist.conditional_lower_pp.isna().sum())} fine estimates because shared dates or valid block draws were too sparse. [Technology comparisons](../outputs/task2/technology_comparisons.csv) · [Stratum effects](../outputs/task2/common_support_effects.csv)",
        "",
        f"The four denominator rows per cell yield {int(matrix.sensitivity_policy_any_threshold_flips.sum())} threshold-classification changes versus the strict observed reference. Across weighting, omission and quantile checks, {int(matrix.robustness_ul_flips.sum())} variant rows change UL classification and {int(matrix.robustness_rtt_flips.sum())} change RTT classification. Yard-crane Wi-Fi 6 UL drops from {select('yard_crane','WIFI6').ul_observed_pct:.3f}% with observed-second weighting to {yard_wifi_equal.ul_availability_pct:.3f}% when giving each session equal weight, including sparsely eligible sessions. [Robustness](../outputs/task2/robustness_results.csv) · [Denominator scenarios]({paths['sensitivity']})",
        "", "## Where and when degradation was observed", "",
        f"Quay-crane 5G SA UL misses are {landing.loc['present','ul_below_threshold_pct']:.2f}% across {int(landing.loc['present','observed_seconds']):,} seconds inside the berth proxy and {landing.loc['absent','ul_below_threshold_pct']:.2f}% across {int(landing.loc['absent','observed_seconds']):,} seconds outside it. RTT >50 ms occurs in {landing.loc['present','rtt_threshold_exceedance_pct']:.2f}% and {landing.loc['absent','rtt_threshold_exceedance_pct']:.2f}% of those intervals. The 06:00–11:59 local band has {sw.loc[6,'ul_below_threshold_pct']:.2f}% UL misses compared with {sw.loc[0,'ul_below_threshold_pct']:.2f}% at 00:00–05:59. Berth geometry, operating schedule and radio conditions are plausible explanations. No directly measured obstruction or congestion is available. Macro distance, RSRP/SINR bands, serving changes and mobility proxies support additional stratification. Wi-Fi AP-level attribution remains unavailable. [Spatial diagnostics](../outputs/task2/spatial_diagnostics.csv) · [Operational diagnostics](../outputs/task2/operational_diagnostics.csv)",
        "",
        f"For yard-crane 5G SA, RTT >50 ms occurs in {yard_distance.loc['[0.0, 250.0)','rtt_threshold_exceedance_pct']:.3f}% of eligible seconds within 250 m of a recorded macro and {yard_distance.loc['[250.0, 500.0)','rtt_threshold_exceedance_pct']:.3f}% at 250–499 m. These rates reflect very few events. AGV 5G SA RTT >30 ms occurs in {agv_hours.loc[18,'rtt_threshold_exceedance_pct']:.2f}% of the 18:00–23:59 band and {agv_hours.loc[0,'rtt_threshold_exceedance_pct']:.2f}% at 00:00–05:59. The campaign cannot isolate load, mobility or coverage effects from scheduling. [Spatial diagnostics](../outputs/task2/spatial_diagnostics.csv) · [Operational diagnostics](../outputs/task2/operational_diagnostics.csv)",
        "", "## Device-specific recommendations", "",
    ])
    for row in rec.itertuples():
        lines.append(f"- **{TYPE_NAME[row.device_type]}.** {row.operational_recommendation} {row.required_changes_and_assumptions}")
    lines.extend([
        "", "[Recommendation evidence and assumptions](../outputs/task2/recommendation_matrix.csv)",
        "", "## Handoff and figures", "",
        "Task 3 uses Task 1's unchanged development eligibility and maintains held-out isolation. Task 2 results inform diagnostic covariates under strict as-of treatment; the Task 4 proposal in `submission/` distinguishes empirical screening from field validation and keeps fallback independent of unverified network guarantees.",
        "", "[Feasibility grid](../outputs/task2/figures/feasibility_matrix.png) · [UL distributions](../outputs/task2/figures/uplink_distributions.png) · "
        "[RTT tails](../outputs/task2/figures/rtt_tail_ccdf.png) · [Availability sensitivity](../outputs/task2/figures/availability_and_abort_sensitivity.png) · "
        "[Fine comparisons](../outputs/task2/figures/fine_common_support_effects.png) · [Berth context](../outputs/task2/figures/quay_berth_context.png)",
        "", "[Methodology](TASK2_STATISTICAL_METHODOLOGY.md) · [Limitations](TASK2_LIMITATIONS.md) · [README](../README.md)", "",
    ])
    path.write_text("\n".join(lines),encoding="utf-8",newline="\n")
