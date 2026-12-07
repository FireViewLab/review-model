-- v5 행동 신호 관측률·편향 조사. 읽기 전용, 1% 표본, 병렬 0.
-- 신호마다 "관측됨(값을 알 수 있음)"과 "양성"을 나눠 플랫폼 × v4 등급, 플랫폼 × 첫 수집 월로 센다.
-- 관측률이 등급이나 수집 시기에 따라 크게 다르면 그 신호는 등급이 아니라 수집 차이를 배운다.
-- 양성 비율은 전체 표본 기준이다(관측 안 된 행은 음성으로 센다). 관측된 행 기준은 양성/관측으로 나눈다.
-- 값은 출력하지 않고 개수와 비율만 낸다.
--   psql ... -f sql/survey_v5_signals.sql
set max_parallel_workers_per_gather = 0;
set statement_timeout = '300s';
begin read only;

\copy (with s as materialized (select r.platform, r.product_id, r.review_id, r.raw_payload p, r.missing_since, r.helpful_count, r.author, r.first_collected_at, r.last_collected_at, (select a.level_v4 from review_analyses a where a.platform = r.platform and a.product_id = r.product_id and a.review_id = r.review_id and a.level_v4 is not null order by a.analysis_job_id desc limit 1) level_v4 from reviews r tablesample system (1) repeatable (7)) select platform, coalesce(level_v4, 'NONE') level_v4, count(*) n, round(avg((p is not null)::int) * 100, 1) raw_obs, round(avg(coalesce(p ? 'isRepurchase' or p ? 'repurchase', false)::int) * 100, 1) repurchase_obs, round(avg(coalesce((p ->> 'isRepurchase')::boolean, (p ->> 'repurchase')::boolean, false)::int) * 100, 1) repurchase_pos, round(avg(coalesce(p ? 'reviewType' or p ? 'freeTrial', false)::int) * 100, 1) trial_obs, round(avg((coalesce(p ->> 'reviewType' in ('GIFT', 'OL_YOUNG'), false) or coalesce((p ->> 'freeTrial')::boolean, false))::int) * 100, 1) trial_pos, round(avg(coalesce(p ? 'isMonthOverReview', false)::int) * 100, 1) month_obs, round(avg(coalesce((p ->> 'isMonthOverReview')::boolean, false)::int) * 100, 1) month_pos, round(avg((last_collected_at > first_collected_at + interval '1 day')::int) * 100, 1) recollected, round(avg((missing_since is not null)::int) * 100, 2) missing_pos, round(avg((helpful_count is not null)::int) * 100, 1) helpful_obs, round(avg((author is not null and author <> '')::int) * 100, 1) author_obs from s group by 1, 2 order by 1, 2) to stdout with csv header

\copy (select platform, to_char(date_trunc('month', first_collected_at), 'YYYY-MM') first_month, count(*) n, round(avg((raw_payload is not null)::int) * 100, 1) raw_obs, round(avg((missing_since is not null)::int) * 100, 2) missing_pos, round(avg((last_collected_at > first_collected_at + interval '1 day')::int) * 100, 1) recollected from reviews tablesample system (1) repeatable (7) group by 1, 2 order by 1, 2) to stdout with csv header

rollback;
