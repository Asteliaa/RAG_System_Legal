{{- define "ca.name" -}}{{ .Release.Name }}-compliance-assistant{{- end -}}
{{- define "ca.labels" -}}
app.kubernetes.io/name: compliance-assistant
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
{{- end -}}
{{- define "ca.env" -}}
envFrom:
  - configMapRef:
      name: {{ include "ca.name" . }}
  - secretRef:
      name: {{ .Values.existingSecret }}
{{- end -}}
