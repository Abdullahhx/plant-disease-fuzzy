import {
  Area, CartesianGrid, ComposedChart, Line, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { SET_COLORS } from "../severity";

// Turn {x: [...], sets: {Low: {y: [...]}, ...}} into Recharts rows [{x, Low, Medium, High}, ...]
function toRows(variable) {
  return variable.x.map((x, i) => {
    const row = { x };
    for (const [name, set] of Object.entries(variable.sets)) row[name] = set.y[i];
    return row;
  });
}

// Read the consequent ("THEN severity is X") out of a rule's text.
const consequentOf = (rule) => rule.match(/THEN severity is (\w+)/)?.[1];

/**
 * Mamdani aggregation, recomputed in the browser for the picture only:
 * each output set is clipped at the strongest rule pointing to it, then the max is taken.
 * The centroid of this shape is the severity score the backend returned.
 */
function aggregatedRows(severityVar, rulesFired) {
  const clip = {};
  for (const r of rulesFired) {
    const set = consequentOf(r.rule);
    clip[set] = Math.max(clip[set] || 0, r.strength);
  }
  return toRows(severityVar).map((row) => {
    let agg = 0;
    for (const name of Object.keys(severityVar.sets)) agg = Math.max(agg, Math.min(row[name], clip[name] || 0));
    return { ...row, aggregated: agg };
  });
}

function MembershipChart({ title, variable, value, valueLabel, memberships, aggregated, height = 170 }) {
  const setNames = Object.keys(variable.sets);
  const rows = aggregated || toRows(variable);
  return (
    <div className="mf-chart">
      <div className="mf-title">
        <span>{title}</span>
        {value !== null && value !== undefined && <span className="mf-value">{valueLabel}</span>}
      </div>
      <ResponsiveContainer width="100%" height={height}>
        <ComposedChart data={rows} margin={{ top: 6, right: 12, bottom: 0, left: -22 }}>
          <CartesianGrid stroke="#e7ece4" vertical={false} />
          <XAxis dataKey="x" type="number" domain={variable.range} tick={{ fontSize: 11 }} tickCount={6} />
          <YAxis domain={[0, 1]} ticks={[0, 0.5, 1]} tick={{ fontSize: 11 }} />
          <Tooltip
            formatter={(v, name) => [Number(v).toFixed(2), name]}
            labelFormatter={(x) => `x = ${Number(x).toFixed(2)}`}
            contentStyle={{ fontSize: 12 }}
          />
          {aggregated && (
            <Area dataKey="aggregated" name="aggregated output" type="linear" stroke="none"
                  fill="#1f2d24" fillOpacity={0.18} isAnimationActive={false} />
          )}
          {setNames.map((name) => (
            <Line key={name} dataKey={name} type="linear" dot={false} stroke={SET_COLORS[name]}
                  strokeWidth={2} isAnimationActive={false} />
          ))}
          {value !== null && value !== undefined && (
            <ReferenceLine x={value} stroke="#1f2d24" strokeDasharray="4 3" strokeWidth={1.5} />
          )}
        </ComposedChart>
      </ResponsiveContainer>
      <div className="mf-legend">
        {setNames.map((name) => (
          <span key={name} className={memberships && memberships[name] > 0 ? "on" : ""}>
            <i style={{ background: SET_COLORS[name] }} />
            {name}
            {memberships && <b>{memberships[name].toFixed(2)}</b>}
          </span>
        ))}
      </div>
    </div>
  );
}

export default function FuzzyPanel({ config, result }) {
  if (!config) return null;
  const { infected_area, confidence, severity } = config.variables;
  const fuzzy = result?.fuzzy;
  const strengthByRule = Object.fromEntries((fuzzy?.rules_fired || []).map((r) => [r.rule, r.strength]));

  return (
    <section className="card fuzzy">
      <div className="fuzzy-head">
        <div>
          <div className="label">How the fuzzy system decided</div>
          <p className="muted small">
            Two inputs are turned into degrees of membership (0 to 1), the rules fire with the
            strength of their weakest condition (AND = min), the clipped output sets are combined
            (max), and the centre of gravity of that shape gives the severity score (centroid).
          </p>
        </div>
      </div>

      {!fuzzy && result && (
        <p className="note">Fuzzy grading was skipped for this image ({result.severity_label === "None" ? "healthy leaf" : "result unsure"}). The membership functions are shown for reference.</p>
      )}

      <div className="mf-grid">
        <MembershipChart
          title="1 · Input: infected area (%)"
          variable={infected_area}
          value={fuzzy ? result.infected_pct : null}
          valueLabel={fuzzy ? `${result.infected_pct.toFixed(1)}%` : ""}
          memberships={fuzzy?.area_memberships}
        />
        <MembershipChart
          title="2 · Input: classifier confidence"
          variable={confidence}
          value={fuzzy ? result.confidence : null}
          valueLabel={fuzzy ? result.confidence.toFixed(2) : ""}
          memberships={fuzzy?.confidence_memberships}
        />
        <MembershipChart
          title="4 · Output: severity (centroid)"
          variable={severity}
          value={fuzzy ? result.severity_score : null}
          valueLabel={fuzzy ? result.severity_score.toFixed(2) : ""}
          memberships={fuzzy?.severity_memberships}
          aggregated={fuzzy ? aggregatedRows(severity, fuzzy.rules_fired) : null}
        />
      </div>

      <div className="label spaced">3 · Rules (firing strength)</div>
      <ol className="rules">
        {config.rules.map((r) => {
          const s = strengthByRule[r.rule] || 0;
          const target = consequentOf(r.rule);
          return (
            <li key={r.rule} className={s > 0 ? "fired" : ""}>
              <span className="rule-text">
                {r.rule.replace(/THEN severity is \w+/, "THEN ")}
                <b style={{ color: SET_COLORS[target] }}>{target}</b>
                {r.flag && <em className="flag" title={r.flag}> + recheck flag</em>}
              </span>
              <span className="bar"><span style={{ width: `${s * 100}%`, background: SET_COLORS[target] }} /></span>
              <span className="rule-strength">{s > 0 ? s.toFixed(2) : "–"}</span>
            </li>
          );
        })}
      </ol>
    </section>
  );
}
