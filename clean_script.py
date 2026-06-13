import os
import re

def remove_emojis_from_file(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()

    # Special handling for app.py
    if filepath.endswith('app.py'):
        content = content.replace('page_icon="🍔",', 'page_icon=None,')
        content = content.replace("content: '⭐';", "content: '';")
        
        # We replace the css logic that relied on emoji icons
        content = content.replace('css = "warning" if "🟡" in insight["icon"] or "⚠️" in insight["icon"] else ""', 'css = insight.get("css_class", "")')
        content = content.replace('css = "danger" if "🔴" in insight["icon"] else css', '')
        
        # Remove emojis from insight display
        content = content.replace('<h4>{insight[\'icon\']} {insight[\'title\']}</h4>', '<h4>{insight[\'title\']}</h4>')
        content = content.replace('<h4>{rec[\'icon\']} {rec[\'title\']}</h4>', '<h4>{rec[\'title\']}</h4>')
        
        # Replace the radio button for Data Preview
        preview_radio = """            preview_option = st.radio(
                "Select Preview Mode",
                ["First 10 Rows", "Entire Dataset Summary"],
                horizontal=True,
                label_visibility="collapsed"
            )
            
            if preview_option == "First 10 Rows":
                display_df = df.head(10).copy()
                if "date" in display_df.columns and pd.api.types.is_datetime64_any_dtype(display_df["date"]):
                    display_df["date"] = display_df["date"].dt.strftime("%Y-%m-%d")
                st.dataframe(display_df, use_container_width=True, height=390)
            else:
                summary_data = {
                    "Metric": [
                        "Total Revenue", 
                        "Average Daily Revenue",
                        "Average Order Value",
                        "Average Delivery Time (min)",
                        "Average Delivery Distance (km)",
                        "Average Delivery Success Rate",
                        "Average Cancellation Rate"
                    ],
                    "Value": [
                        f"₱{df['total_daily_revenue_php'].sum():,.2f}" if "total_daily_revenue_php" in df else "N/A",
                        f"₱{df['total_daily_revenue_php'].mean():,.2f}" if "total_daily_revenue_php" in df else "N/A",
                        f"₱{df['avg_order_value_php'].mean():,.2f}" if "avg_order_value_php" in df else "N/A",
                        f"{df['avg_delivery_time_min'].mean():,.2f}" if "avg_delivery_time_min" in df else "N/A",
                        f"{df['avg_delivery_distance_km'].mean():,.2f}" if "avg_delivery_distance_km" in df else "N/A",
                        f"{df['delivery_success_rate'].mean():,.2%}" if "delivery_success_rate" in df else "N/A",
                        f"{df['cancellation_rate'].mean():,.2%}" if "cancellation_rate" in df else "N/A"
                    ]
                }
                summary_df = pd.DataFrame(summary_data)
                st.dataframe(summary_df, use_container_width=True, height=390, hide_index=True)"""
        
        content = re.sub(r'            display_df = df\.head\(10\)\.copy\(\).*?st\.dataframe\(display_df, use_container_width=True, height=390\)', preview_radio, content, flags=re.DOTALL)
        
        # Add flex styling to kpi cards for symmetry
        content = content.replace(
            '        transition: transform 0.2s ease, border-color 0.2s ease;',
            '        transition: transform 0.2s ease, border-color 0.2s ease;\n        height: 100%;\n        display: flex;\n        flex-direction: column;\n        justify-content: center;'
        )

    # Special handling for insights.py
    if filepath.endswith('insights.py'):
        content = content.replace('"icon": quality_icon,', '"icon": "", "css_class": "" if r2 >= 0.70 else ("warning" if r2 >= 0.50 else "danger"),')
        content = content.replace('"icon": "🟢" if f_pval < 0.05 else "🔴",', '"icon": "", "css_class": "" if f_pval < 0.05 else "danger",')
        content = content.replace('"icon": "🟢" if jb_normal == "Yes" else "🟡",', '"icon": "", "css_class": "" if jb_normal == "Yes" else "warning",')
        
        # Replace all static "icon": "emoji", with "icon": "",
        content = re.sub(r'"icon":\s*"[^a-zA-Z0-9\s]+",', '"icon": "",', content)

    # Global emoji removal
    emoji_pattern = re.compile(r'[\U00010000-\U0010ffff\u2600-\u27BF\u2300-\u23FF\u2B50\u2139\u25B6\u25C0]')
    content = emoji_pattern.sub('', content)

    # Write back
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(content)

for f in os.listdir('.'):
    if f.endswith('.py') and f != 'clean_script.py':
        remove_emojis_from_file(f)

print('Cleaned files.')
