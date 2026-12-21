"""Focused EDA figures with fixed evidence selection and Vietnamese labels."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.eda_profiles import KPI, UNITS, validated_values
from src.eda_study import LEAD_BANDS, MARGINS


BLUE="#245786"
ORANGE="#A24A25"
GREEN="#137B70"
GRAY="#5B6774"
LABELS={"ul_mbps":"Uplink","dl_mbps":"Downlink","rtt_ms":"RTT","rsrp_dbm":"RSRP",
        "sinr_db":"SINR","pkt_loss_pct":"Packet loss","owd_ul_ms":"One-way delay","ul_rolling_std_5":"Biến động UL 5 giây"}


def plot_all(directory, focus, traces, events, suff, study, tables):
    plt.rcParams.update({"figure.dpi":140,"font.size":9,"axes.spines.top":False,"axes.spines.right":False})
    def save(fig,name,title):
        fig.suptitle(title,fontweight="bold",y=1.01)
        fig.tight_layout()
        fig.savefig(directory/f"{name}.png",bbox_inches="tight",metadata={"Software":"TEMIX EDA"})
        plt.close(fig)

    keys=["Thiết bị","Yêu cầu","Phiên đo","Đo KPI 1 Hz","Site / AP","Lịch tàu","Query","History 60 s"]
    positions=[(.08,.8),(.08,.27),(.35,.77),(.63,.77),(.89,.9),(.89,.61),(.35,.27),(.63,.27)]
    fig,ax=plt.subplots(figsize=(8,2.9))
    ax.set_axis_off()
    for i,(x,y) in enumerate(positions):
        ax.text(x,y,keys[i],ha="center",va="center",fontsize=10,
                bbox=dict(boxstyle="round,pad=0.48",fc="#E9F0F6" if i<6 else "#FBEFD9",ec=BLUE if i<6 else ORANGE))
    for a,b,d in [(0,2,"device_id"),(2,3,"session_id"),(2,6,"session_id"),(6,7,"query_id"),
                  (0,1,"device_type"),(4,3,"serving"),(5,3,"UTC / x")]:
        x,y=positions[a]; u,v=positions[b]
        ax.annotate("",xy=(u,v),xytext=(x,y),arrowprops=dict(arrowstyle="->",color=GRAY,shrinkA=28,shrinkB=28))
        ax.text((x+u)/2,(y+v)/2+.045,d,ha="center",fontsize=7,color=GRAY)
    ax.text(.5,.03,"Vàng: nhánh held-out, chỉ dùng cho nhiệm vụ chấm điểm sau này",ha="center",color=ORANGE)
    save(fig,"data_lineage","Quan hệ giữa 8 tệp dữ liệu gốc")

    fig,axes=plt.subplots(2,4,figsize=(11,5.3))
    for ax,field in zip(axes.ravel(),KPI):
        values=validated_values(focus,field)
        values=values[np.isfinite(values)]
        log=field in ("rtt_ms","owd_ul_ms")
        if log:
            bins=np.geomspace(max(.1,values[values>0].min()),values.max(),38)
        else:
            bins=38
        ax.hist(values,bins=bins,color=BLUE,edgecolor="white",linewidth=.2)
        if log:
            ax.set_xscale("log")
        if field in ("ul_mbps","rtt_ms"):
            ax.axvline(30 if field=="ul_mbps" else 50,color=ORANGE,linestyle="--")
        ax.set(title=f"{LABELS[field]} · n={len(values):,}",xlabel=UNITS[field],ylabel="Số giây")
    axes.ravel()[-1].set_axis_off()
    save(fig,"kpi_distributions","Phân phối KPI | 5G SA cẩu bờ, dữ liệu phát triển")

    e=events.loc[events.record_type.eq("UL_DEGRADATION")].copy()
    candidates=e.loc[e.onset_index.ge(60) & ~e.right_censored.eq(True)]
    target=candidates.observed_low_seconds.median()
    typical=candidates.loc[candidates.observed_low_seconds.sub(target).abs().idxmin()]
    longest=candidates.sort_values(["observed_low_seconds","event_id"],ascending=[False,True]).iloc[0]
    fig,axes=plt.subplots(2,1,figsize=(9,5.5))
    for ax,row,kind in zip(axes,(typical,longest),("Thời lượng gần trung vị","Dài nhất trong nhóm đủ tiền sử")):
        t=traces[row.trace_id]
        i=int(row.onset_index); j=int(row.end_index)
        end=min(len(t),max(i+31,j+11))
        loc=np.arange(i-60,end)
        ax.plot(loc-i,t.ul_mbps.iloc[loc],color=BLUE,linewidth=1.4,label="UL")
        ax.axhline(30,color=ORANGE,ls="--",label="Ngưỡng 30 Mbps")
        ax.axhline(40,color=GREEN,ls=":",label="Ngưỡng khỏe 40 Mbps")
        ax.axvspan(0,j-i+.5,color="#F7D9C2",alpha=.55)
        ax.set(xlabel="Giây so với quan sát đầu tiên dưới 30 Mbps",ylabel="UL (Mbps)",
               title=f"{kind} · {row.event_id} · {row.device_id} · {int(row.observed_low_seconds)} giây thấp")
    axes[0].legend(ncols=3,frameon=False,fontsize=8)
    save(fig,"representative_trajectories","Hai trace từ dữ liệu gốc, chọn theo thời lượng")
    cases=pd.DataFrame([dict(record_type="REPRESENTATIVE_CASE",selection=name,event_id=row.event_id,session_id=row.session_id,
        device_id=row.device_id,local_date=row.local_date,observed_span_s=row.observed_low_seconds)
        for row,name in [(typical,"MEDIAN_DURATION_ELIGIBLE"),(longest,"MAXIMUM_DURATION_ELIGIBLE")]])

    fig,(ax,bx)=plt.subplots(1,2,figsize=(9.6,3.5))
    ax.hist(e.observed_low_seconds,bins=[.5,1.5,2.5,5.5,10.5,20.5,50.5,100.5,250.5,e.observed_low_seconds.max()+1]
            if e.observed_low_seconds.max()>250 else [0,1,2,5,10,20,50,100,250],color=BLUE,rwidth=.92)
    ax.set(xlabel="Giây UL <30 ghi nhận trong đợt",ylabel="Số đợt (log)",yscale="log",title=f"Thời lượng (n={len(e):,})")
    cats=e.timing_category.value_counts()
    vi={"abrupt_observed_step":"Giảm đột ngột","gradual_observed_decline":"Giảm dần",
        "ambiguous_pattern":"Mơ hồ","insufficient_pre_history":"Thiếu lịch sử"}
    bx.barh([vi[k] for k in cats.index],cats,color=ORANGE)
    bx.set(xlabel="Số đợt (nhóm loại trừ nhau)",title="Hình thái tại onset")
    save(fig,"failure_duration_taxonomy","Thời lượng và hình thái đợt suy giảm UL")

    trajectories=tables["pre_failure_trajectories"]
    fig,axes=plt.subplots(2,3,figsize=(10,5.9))
    for ax,field in zip(axes.ravel(),("ul_mbps","dl_mbps","sinr_db","rsrp_dbm","rtt_ms","pkt_loss_pct")):
        t=trajectories.loc[trajectories.metric.eq(field)]
        for arm,color,name in (("event",ORANGE,"Trước đợt"),("control",BLUE,"Đối chứng")):
            ax.plot(t.relative_second,t[f"{arm}_median"],color=color,label=name,lw=1.4)
            ax.fill_between(t.relative_second,t[f"{arm}_p25"],t[f"{arm}_p75"],color=color,alpha=.13)
        ax.axvline(-10,color=GRAY,linestyle=":",lw=1)
        if field=="ul_mbps":
            ax.axhline(30,color=ORANGE,linestyle="--",lw=.8)
        ax.set(xlabel="Giây trước onset",ylabel=UNITS[field],title=LABELS[field])
    axes[0,0].legend(frameon=False,ncols=2,fontsize=7)
    save(fig,"pre_failure_trajectories",f"Trung vị và IQR trước onset | {len(study)} cặp cùng phiên")

    effects=tables["healthy_control_comparisons"]
    eff=effects[(effects.record_type=="LEAD_BAND_SUMMARY")&(effects.scope=="overall")&effects.metric.isin(MARGINS)].copy()
    eff["scaled"]=eff.paired_median_difference/eff.metric.map(MARGINS)
    pivot=eff.pivot(index="metric",columns="lead_band",values="scaled").reindex(index=list(MARGINS),columns=[a for a,b,c in LEAD_BANDS])
    fig,ax=plt.subplots(figsize=(8.1,4.3))
    limit=max(1.,float(np.abs(pivot.to_numpy()).max()))
    im=ax.imshow(pivot,aspect="auto",cmap="RdBu_r",vmin=-limit,vmax=limit)
    ax.set(xticks=range(len(pivot.columns)),xticklabels=pivot.columns,yticks=range(len(pivot.index)),
           yticklabels=[LABELS[k] for k in pivot.index],xlabel="Dải thời gian trước onset")
    for i,metric in enumerate(pivot.index):
        for j,b in enumerate(pivot.columns):
            x=eff.loc[eff.metric.eq(metric)&eff.lead_band.eq(b),"paired_median_difference"].iloc[0]
            unit=UNITS.get(metric,"Mbps")
            ax.text(j,i,f"{x:+.1f} {unit}",ha="center",va="center",
                    color="white" if abs(pivot.iloc[i,j])>.65*limit else "#17232F",fontsize=8)
    fig.colorbar(im,ax=ax,label="Chênh lệch / ngưỡng mô tả",shrink=.8)
    save(fig,"healthy_control_effects",f"Chênh lệch trước suy giảm − cửa sổ khỏe | {len(study)} cặp")

    lag=tables["lagged_relationships"]
    fig,ax=plt.subplots(figsize=(8,3.4))
    for field in ("sinr_db","rsrp_dbm","rtt_ms","pkt_loss_pct","dl_mbps"):
        g=lag.loc[(lag.record_type=="SUMMARY")&(lag.signal==field)&(lag.outcome=="ul_mbps")]
        ax.plot(g.lag_s,g.rank_correlation,marker="o",label=LABELS[field])
    ax.axhline(0,color=GRAY,lw=.7)
    ax.set(xlabel="Lag (giây), KPI ở t so với UL ở t+lag",ylabel="Spearman trung vị theo trace")
    ax.legend(ncols=5,frameon=False,fontsize=8)
    save(fig,"lagged_relationships",f"Liên hệ KPI theo lag | {focus.session_id.nunique()} phiên 5G SA cẩu bờ")

    loc=tables["spatial_diagnostics"]
    group=loc[(loc.record_type=="BERTH_STRATIFIED")&(loc.scope=="device")]
    fig,(ax,bx)=plt.subplots(1,2,figsize=(9.6,3.5))
    x=np.arange(len(group))
    ax.bar(x-.18,group.ul_failure_pct_outside,.36,color=BLUE,label="Ngoài berth proxy")
    ax.bar(x+.18,group.ul_failure_pct_inside,.36,color=ORANGE,label="Trong berth proxy")
    ax.set(xticks=x,xticklabels=group.stratum,ylabel="Tỷ lệ UL <30 Mbps (%)",xlabel="Thiết bị")
    ax.legend(frameon=False)
    sites=focus.loc[focus.spatial_valid].assign(low=lambda f:f.ul_mbps.lt(30))
    mapa=100*sites.groupby(["device_id","x_band_start_m"],observed=True).low.mean().unstack()
    img=bx.imshow(mapa.to_numpy(dtype=float,na_value=np.nan),aspect="auto",cmap="YlOrRd",vmin=0,vmax=100)
    bx.set(xticks=range(len(mapa.columns)),xticklabels=[str(int(v)) for v in mapa.columns],
           yticks=range(len(mapa.index)),yticklabels=mapa.index,xlabel="Mép băng x (m), mỗi băng 300 m")
    fig.colorbar(img,ax=bx,label="UL <30 Mbps (%)")
    save(fig,"berth_context",f"UL theo lịch tàu và vị trí | {len(sites):,} giây có tọa độ")

    fig,ax=plt.subplots(figsize=(9.1,3.5))
    grid=e.groupby(["device_id","local_date"]).size().unstack(fill_value=0)
    g=ax.imshow(grid,aspect="auto",cmap="Blues")
    ax.set(xticks=np.arange(len(grid.columns)),xticklabels=[s[5:] for s in grid.columns],yticks=np.arange(len(grid.index)),yticklabels=grid.index,
           xlabel="Ngày địa phương (tháng-ngày)")
    fig.colorbar(g,ax=ax,label="Số đợt dưới 30 Mbps")
    save(fig,"event_concentration",f"Phân bố {len(e):,} đợt qua thiết bị và ngày")

    overall=suff.loc[suff.scope.eq("overall")].iloc[0]
    fig,ax=plt.subplots(figsize=(8,4.5))
    vertical=["Giây hợp lệ","Đủ 60 s lịch sử","Anchor khỏe","Âm xác nhận","Dương quan sát","Chưa rõ"]
    counts=[overall[k] for k in ("eligible_seconds","valid_60s_histories","healthy_anchors","negative_anchors","positive_anchors","unresolved_anchors")]
    ax.barh(vertical,counts,color=[BLUE,BLUE,BLUE,GREEN,ORANGE,GRAY])
    ax.invert_yaxis()
    for i,n in enumerate(counts):
        ax.text(n+max(counts)*.015,i,f"{n:,}",va="center")
    ax.set(xlim=(0,max(counts)*1.19),xlabel="Số giây hoặc anchor")
    save(fig,"eligibility_funnel","Từ dữ liệu phát triển đến hỗ trợ nhãn")
    return cases
