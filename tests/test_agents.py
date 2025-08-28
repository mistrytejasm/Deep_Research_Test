import requests
import json
import textwrap
from datetime import datetime


def display_full_research_results():
    url = "http://localhost:8000/api/v1/research"

    # Take query from user instead of hardcoding
    user_query = input("🔍 Enter your research query: ").strip()
    if not user_query:
        print("❌ No query entered. Exiting.")
        return

    payload = {
        "query": user_query,
        "depth": 5,
        "max_sources": 20
    }

    print("🔍 DEEP RESEARCH AGENT - FULL OUTPUT TEST")
    print("=" * 60)
    print(f"📋 Query: {payload['query']}")
    print(f"🔧 Depth: {payload['depth']}")
    print(f"📊 Max Sources: {payload['max_sources']}")
    print(f"🕐 Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    try:
        print("📡 Sending request to Research Agent...")
        response = requests.post(url, json=payload, timeout=300)

        if response.status_code == 200:
            result = response.json()

            # ================ SUMMARY SECTION ================
            print("\n" + "🎯 RESEARCH SUMMARY".center(60, "="))
            print(f"✅ Status: SUCCESS")
            print(f"📊 Confidence Score: {result.get('confidence_score', 0):.2%}")
            print(f"🔗 Total Sources Found: {result.get('total_sources', 'N/A')}")
            print(f"⏱️ Processing Time: {result.get('processing_time', 0):.2f} seconds")
            print(f"💡 Insights Generated: {len(result.get('insights', []))}")
            print(f"📝 Report Length: {len(result.get('final_report', ''))} characters")

            # ================ INSIGHTS SECTION ================
            insights = result.get('insights', [])
            if insights:
                print("\n" + "💡 KEY INSIGHTS DISCOVERED".center(60, "="))
                for i, insight in enumerate(insights, 1):
                    wrapped_insight = textwrap.fill(
                        insight,
                        width=55,
                        initial_indent=f"{i}. ",
                        subsequent_indent="   "
                    )
                    print(wrapped_insight)
                    print()

            # ================ SOURCES SECTION ================
            sources = result.get('sources', [])
            if sources:
                print("🔗 ALL SOURCES ANALYZED".center(60, "="))
                print(f"Found {len(sources)} unique sources:\n")
                for i, source in enumerate(sources, 1):
                    print(f"[{i:2d}] {source}")
                    if i % 5 == 0 and i < len(sources):
                        print()
                print("\n" + "─" * 60)

            # ================ FULL REPORT SECTION ================
            full_report = result.get('final_report', 'No report generated')
            if full_report and full_report != 'No report generated':
                print("\n" + "📄 COMPLETE RESEARCH REPORT".center(60, "="))
                print()
                report_lines = full_report.split('\n')
                for line in report_lines:
                    if line.strip():
                        if line.startswith('# '):
                            print(f"\n{line}")
                            print("=" * len(line))
                        elif line.startswith('## '):
                            print(f"\n{line}")
                            print("-" * len(line))
                        elif line.startswith('### '):
                            print(f"\n{line}")
                        else:
                            wrapped_line = textwrap.fill(line, width=80)
                            print(wrapped_line)
                    else:
                        print()
                print("\n" + "=" * 60)

            # ================ METADATA SECTION ================
            print("\n" + "📊 DETAILED METADATA".center(60, "="))
            print(f"Original Query: {result.get('query', 'N/A')}")
            print(f"Response Status: {response.status_code}")
            print(f"Content Type: {response.headers.get('content-type', 'Unknown')}")
            print(f"Request ID: {response.headers.get('x-request-id', 'N/A')}")
            print(f"Server Process Time: {response.headers.get('x-process-time', 'N/A')}")

            if full_report:
                word_count = len(full_report.split())
                paragraph_count = len([p for p in full_report.split('\n\n') if p.strip()])
                print(f"Report Word Count: {word_count}")
                print(f"Report Paragraphs: {paragraph_count}")

            print("=" * 60)
            print("🎉 RESEARCH COMPLETED SUCCESSFULLY!")

        else:
            print(f"\n❌ ERROR OCCURRED")
            print(f"Status Code: {response.status_code}")
            print(f"Response: {response.text}")
            try:
                error_detail = response.json()
                print(f"Error Detail: {json.dumps(error_detail, indent=2)}")
            except:
                pass

    except requests.exceptions.Timeout:
        print("\n⏰ REQUEST TIMEOUT")
    except requests.exceptions.RequestException as e:
        print(f"\n🚫 REQUEST FAILED: {e}")
    except Exception as e:
        print(f"\n🚫 UNEXPECTED ERROR: {e}")


if __name__ == "__main__":
    print("🤖 DEEP RESEARCH AGENT")
    print("=" * 50)
    display_full_research_results()
