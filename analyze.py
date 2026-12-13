"""Recalculate tables and figures exclusively from saved measurements."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SCENARIOS = {'stable':'Стабильная сеть', 'churn':'Динамика + массовый уход', 'mass':'Массовый отказ'}
ALG = ['Chord','Ping-pong']
COLORS = ['#2463a0','#ce6928']


def load(path):
    return np.genfromtxt(path, delimiter=',', names=True, dtype=None, encoding='utf-8')


def write_rows(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def analyze(root=Path('results')):
    cfg = json.loads((root/'config.json').read_text(encoding='utf-8'))
    data, ep = load(root/'lookups.csv'), load(root/'epochs.csv')
    figures = root/'figures'
    figures.mkdir(exist_ok=True)
    summary, runs, windows, recovery = [], [], [], []
    for scenario in SCENARIOS:
        for alg in ALG:
            d = data[(data['scenario']==scenario)&(data['algorithm']==alg)]
            good = d[d['success']==1]
            row = dict(scenario=scenario,algorithm=alg,queries=len(d),successes=len(good),
                       success_pct=100*len(good)/len(d))
            for name in ['hops','latency_ms','messages']:
                row[name+'_mean'] = float(good[name].mean())
                row[name+'_std'] = float(good[name].std(ddof=1))
                row[name+'_p95'] = float(np.percentile(good[name],95))
            row['messages_all_per_success'] = float(d['messages'].sum()/len(good))
            row['latency_all_mean'] = float(d['latency_ms'].mean())
            ee = ep[ep['scenario']==scenario]
            prefix = 'chord' if alg=='Chord' else 'pingpong'
            row['state_mean'] = float(np.average(ee[prefix+'_state'],weights=ee['active']))
            row['maintenance_per_node_s'] = float(ee[prefix+'_maintenance'].sum()/(ee['active'].sum()*cfg['maintenance_s']))
            means = []
            for seed in cfg['seeds']:
                x = d[d['seed']==seed]
                z = x[x['success']==1]
                r = dict(scenario=scenario,algorithm=alg,seed=seed,success_pct=float(100*x['success'].mean()),
                         hops_mean=float(z['hops'].mean()),latency_ms_mean=float(z['latency_ms'].mean()),messages_mean=float(z['messages'].mean()))
                runs.append(r)
                means.append(r)
                win_rates = []
                for t in range(0,cfg['duration_s'],cfg['window_s']):
                    a = x[(x['time_s']>=t)&(x['time_s']<t+cfg['window_s'])]
                    b = a[a['success']==1]
                    rr = dict(scenario=scenario,algorithm=alg,seed=seed,time_s=t,queries=len(a),
                              success_pct=float(a['success'].mean()*100),hops_mean=float(b['hops'].mean()),
                              latency_ms_mean=float(b['latency_ms'].mean()),messages_mean=float(b['messages'].mean()))
                    windows.append(rr)
                    win_rates.append(rr['success_pct'])
                if scenario != 'stable':
                    shock = cfg['duration_s']/2
                    pre = x[(x['time_s']>=shock-120)&(x['time_s']<shock)]
                    threshold = max(0,100*pre['success'].mean()-5)
                    start = int(shock/cfg['window_s'])
                    after = np.array(win_rates[start:])
                    # Completion time of 3 consecutive 30-s windows above threshold;
                    # zero indicates no initial observable drop in the first window.
                    if after[0] >= threshold:
                        value,status = 0.,'no_initial_drop'
                    else:
                        matches = [i for i in range(len(after)-2) if np.all(after[i:i+3]>=threshold)]
                        value = float((matches[0]+3)*cfg['window_s']) if matches else None
                        status = 'recovered' if matches else 'censored'
                    recovery.append(dict(scenario=scenario,algorithm=alg,seed=seed,threshold_pct=float(threshold),
                                         recovery_s=value,status=status))
            for metric in ['success_pct','hops_mean','latency_ms_mean','messages_mean']:
                arr = np.array([m[metric] for m in means])
                row[metric+'_ci95_half'] = float(2.776445*arr.std(ddof=1)/np.sqrt(len(arr)))
            summary.append(row)
    write_rows(root/'summary.csv',summary)
    write_rows(root/'runs.csv',runs)
    write_rows(root/'windows.csv',windows)
    write_rows(root/'recovery.csv',recovery)
    (root/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    (root/'recovery.json').write_text(json.dumps(recovery,ensure_ascii=False,indent=2),encoding='utf-8')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    def save(name):
        plt.tight_layout()
        plt.savefig(figures/(name+'.png'),dpi=160)
        plt.close()
    fig,axes = plt.subplots(2,3,figsize=(12,7))
    metrics = [('hops_mean','Хопы успешного поиска'),('latency_ms_mean','Задержка успешного поиска, мс'),
               ('messages_mean','Сообщения успешного поиска'),('success_pct','Успешные поиски, %'),
               ('state_mean','Записи таблицы, на узел'),('maintenance_per_node_s','Служебные сообщения / (узел·с)')]
    for ax,(metric,label) in zip(axes.flat,metrics):
        for j,alg in enumerate(ALG):
            vals = [next(r for r in summary if r['scenario']==s and r['algorithm']==alg)[metric] for s in SCENARIOS]
            ax.bar(np.arange(3)+(j-.5)*.35,vals,.35,label=alg,color=COLORS[j])
        ax.set_xticks(range(3),['Без отказов','Динамика','Массовый'])
        ax.set_title(label,fontsize=10)
        if metric not in ['success_pct','maintenance_per_node_s']:
            ax.set_yscale('log')
        ax.grid(axis='y',alpha=.2)
    axes[0,0].legend()
    save('comparison')
    for s in SCENARIOS:
        fig,axes = plt.subplots(1,3,figsize=(12,3.8))
        for ax,metric,title in zip(axes,['hops','latency_ms','messages'],['Хопы','Задержка, мс','Сообщения']):
            for alg,color in zip(ALG,COLORS):
                d = data[(data['scenario']==s)&(data['algorithm']==alg)&(data['success']==1)][metric]
                x = np.sort(d)
                ax.plot(x,np.arange(1,len(x)+1)/len(x),label=alg,color=color)
            ax.set_xscale('symlog',linthresh=1)
            ax.set_xlabel(title)
            ax.set_ylabel('Накопленная доля (ECDF)')
            ax.grid(alpha=.2)
        axes[0].legend()
        fig.suptitle(SCENARIOS[s]+': распределения успешных поисков')
        save('distribution_'+s)
        fig,axes = plt.subplots(3,2,figsize=(12,9))
        for ax,(metric,label) in zip(axes.flat,metrics):
            for alg,color in zip(ALG,COLORS):
                xs,ys = [],[]
                for t in range(0,cfg['duration_s'],cfg['window_s']):
                    xs.append(t+cfg['window_s']/2)
                    if metric in ['state_mean','maintenance_per_node_s']:
                        z=ep[(ep['scenario']==s)&(ep['time_s']>=t)&(ep['time_s']<t+cfg['window_s'])]
                        pre='chord' if alg=='Chord' else 'pingpong'
                        ys.append(float(np.average(z[pre+'_state'],weights=z['active'])) if metric=='state_mean' else float(z[pre+'_maintenance'].sum()/(z['active'].sum()*cfg['maintenance_s'])))
                    else:
                        z=[r[metric] for r in windows if r['scenario']==s and r['algorithm']==alg and r['time_s']==t]
                        ys.append(np.mean(z))
                ax.plot(xs,ys,label=alg,color=color)
            if metric not in ['success_pct','maintenance_per_node_s']:
                ax.set_yscale('log')
            if s!='stable': ax.axvline(600,color='black',ls='--',alpha=.6)
            ax.set_title(label,fontsize=10)
            ax.set_xlabel('Время симуляции, с')
            ax.grid(alpha=.2)
        axes[0,0].legend()
        fig.suptitle(SCENARIOS[s]+': средние по окнам 30 с и пяти запускам')
        save('timeline_'+s)
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for s in SCENARIOS:
        ee=ep[ep['scenario']==s]
        xs=np.unique(ee['time_s'])
        axes[0].plot(xs,[100*(1-ee[ee['time_s']==t]['active'].mean()/cfg['nodes']) for t in xs],label=SCENARIOS[s])
    axes[0].set(xlabel='Время, с',ylabel='Недоступные узлы, %')
    axes[0].legend(fontsize=8)
    labels=[]
    for i,(s,alg) in enumerate((s,a) for s in ['churn','mass'] for a in ALG):
        rr=[r for r in recovery if r['scenario']==s and r['algorithm']==alg]
        labels.append(('Динамика' if s=='churn' else 'Массовый')+'\n'+alg)
        for j,r in enumerate(rr):
            axes[1].scatter(i+(j-2)*.07,600 if r['recovery_s'] is None else r['recovery_s'],
                            marker='^' if r['recovery_s'] is None else 'o',color=COLORS[i%2])
    axes[1].set_xticks(range(4),labels,fontsize=8)
    axes[1].set_ylabel('Время восстановления, с')
    axes[1].set_title('Круг: нет начального падения; треугольник: >600 с\nПорог: предаварийный уровень минус 5 п.п.',fontsize=9)
    save('failures_recovery')
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    return summary


if __name__=='__main__':
    analyze()
