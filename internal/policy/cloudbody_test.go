package policy

import (
	"bytes"
	"testing"
)

func TestNormalizeCloudProvider(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name      string
		in        string
		want      string
		sameSlice bool
	}{
		{
			name:      "no provider key returns same slice",
			in:        "{\n  \"z\": \"<b> & \\u2028\",\n  \"model\": \"openai/gpt-4o\"\n}\n",
			sameSlice: true,
		},
		{
			name:      "null provider returns same slice",
			in:        `{"model":"openai/gpt-4o","provider":null}`,
			sameSlice: true,
		},
		{
			name:      "clean provider object returns same slice",
			in:        "{\n  \"z\": \"keep\\n\",\n  \"provider\": {\"only\": [\"anthropic\"], \"min_privacy\": \"confidential\"},\n  \"model\": \"openai/gpt-4o\"\n}\n",
			sameSlice: true,
		},
		{
			name:      "provider object without only or order returns same slice",
			in:        `{"model":"openai/gpt-4o","provider":{"sort":"price","min_privacy":"zdr"}}`,
			sameSlice: true,
		},
		{
			name: "plain string becomes only object preserving surrounding bytes",
			in:   "{\n  \"z_first\": \"<b> & \\u2028\",\n  \"provider\" : \"anthropic\" ,\n  \"metadata\": {\"provider\": \"keep-nested\"},\n  \"messages\": [{\"role\":\"user\",\"content\":\"{\\\"provider\\\":\\\"keep\\\"}\"}]\n}\n",
			want: "{\n  \"z_first\": \"<b> & \\u2028\",\n  \"provider\" : {\"only\":[\"anthropic\"]} ,\n  \"metadata\": {\"provider\": \"keep-nested\"},\n  \"messages\": [{\"role\":\"user\",\"content\":\"{\\\"provider\\\":\\\"keep\\\"}\"}]\n}\n",
		},
		{
			name: "plain string trimmed",
			in:   `{"model":"m","provider":"  openai  "}`,
			want: `{"model":"m","provider":{"only":["openai"]}}`,
		},
		{
			name: "blank string removes provider field",
			in:   "{\n  \"z\": \"<b> & \\u2028\",\n  \"provider\": \"   \",\n  \"model\": \"m\"\n}\n",
			want: "{\n  \"z\": \"<b> & \\u2028\",\n  \"model\": \"m\"\n}\n",
		},
		{
			name: "empty string as last field removes provider cleanly",
			in:   "{\n  \"model\": \"m\",\n  \"provider\": \"\"\n}\n",
			want: "{\n  \"model\": \"m\"\n}\n",
		},
		{
			name: "plain string trustedrouter removes provider field",
			in:   `{"model":"m","provider":"TrustedRouter","messages":[]}`,
			want: `{"model":"m","messages":[]}`,
		},
		{
			name: "strips local and trustedrouter from only and order case-insensitively",
			in:   "{\n  \"z\": \"<b> & \\u2028\",\n  \"provider\": {\n    \"sort\": \"price\",\n    \"only\": [\"TrustedRouter\", \"anthropic\", \"LOCAL\"],\n    \"order\": [\"local\", \"openai\", \"trustedrouter\"]\n  },\n  \"model\": \"m\"\n}\n",
			want: "{\n  \"z\": \"<b> & \\u2028\",\n  \"provider\": {\n    \"sort\": \"price\",\n    \"only\": [\"anthropic\"],\n    \"order\": [\"openai\"]\n  },\n  \"model\": \"m\"\n}\n",
		},
		{
			name: "drops list that becomes empty and keeps other provider fields verbatim",
			in:   "{\n  \"model\": \"m\",\n  \"provider\": {\n    \"only\": [\"TRUSTEDROUTER\"],\n    \"min_privacy\": \"confidential\",\n    \"order\": [\"Local\", \"anthropic\"]\n  }\n}\n",
			want: "{\n  \"model\": \"m\",\n  \"provider\": {\n    \"min_privacy\": \"confidential\",\n    \"order\": [\"anthropic\"]\n  }\n}\n",
		},
		{
			name: "drops provider object when all lists become empty",
			in:   "{\n  \"z\": \"keep\\t\",\n  \"provider\": {\"only\": [\"TrustedRouter\"], \"order\": [\"LOCAL\", \"trustedrouter\"]},\n  \"model\": \"m\"\n}\n",
			want: "{\n  \"z\": \"keep\\t\",\n  \"model\": \"m\"\n}\n",
		},
		{
			name: "comma-string order strips local",
			in:   `{"model":"m","provider":{"order":"Local,anthropic"}}`,
			want: `{"model":"m","provider":{"order":["anthropic"]}}`,
		},
		{
			name: "comma-string order with only own names drops provider",
			in:   `{"model":"m","provider":{"order":"local,TrustedRouter"}}`,
			want: `{"model":"m"}`,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			in := []byte(tc.in)
			got, err := NormalizeCloudProvider(in)
			if err != nil {
				t.Fatalf("NormalizeCloudProvider() error = %v", err)
			}
			if tc.sameSlice {
				if len(got) != len(in) || (len(in) > 0 && &got[0] != &in[0]) {
					t.Fatalf("expected original slice to be returned unchanged; got %q", got)
				}
				return
			}
			if !bytes.Equal(got, []byte(tc.want)) {
				t.Fatalf("got:\n%s\nwant:\n%s", got, tc.want)
			}
		})
	}
}
